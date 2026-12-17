# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1-Flash's DSpark draft Markov steps on vLLM (fused_markov.sample_sequential, CPU): which steps the route
hands deepseek_v41_draft_markov_split, what it hands it of vLLM's, and which go back to vLLM's fused steps or, for more
requests than those take, to its speculator's loop.

The route keeps, for the process, the draft's judgement by speculator, the dispatcher's verdict and the first call's
check by request count, and the group by serving kernel; every test starts from none (``api.forget``)."""

import inspect
import itertools
import logging
import sys
import types
from types import SimpleNamespace

import pytest
import torch

import aklr.plugins.vllm as plugin
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.deepseek_v41.draft_head import api as draft_head
from aklr.plugins.vllm.models.deepseek_v41.draft_markov_split import api
from aklr.plugins.vllm.models.deepseek_v41.draft_markov_split.contract import DEEPSEEK_V41_DRAFT_MARKOV_SPLIT

CALLEE = "vllm.models.deepseek_v41.amd.ops.fused_markov.sample_sequential"
(SAMPLE,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)

TP, REQS, STEPS, COLS, RANK, SLOTS, TOKENS, HIDDEN = 4, 2, 5, 16, 8, 8, 16, 6
VOCAB = TP * COLS
# vLLM's fused steps take up to FUSED requests on gfx950 (fused_markov.MAX_ROWS_GFX950); WIDE are its loop's
FUSED, WIDE = 5, 7
NAMES = ("logits", "embed_weight", "proj_weight", "input_ids", "anchor_idx", "slots", "positions", "temperature",
         "seeds", "cache")  # fmt: skip
BF16 = torch.bfloat16
SERIAL = itertools.count(1)


class Op:
    """The op as the route sees it: its calls, what its dispatcher answers, the tokens it writes and the cache columns
    it writes of each step's row (``columns``: a slice, or None for vLLM's whole row). With ``gather`` (vLLM's TP
    group's, ``rank`` this one) it is a correct kernel instead: the contract's reference on every rank's columns of the
    logits, its tokens moved by ``shift`` and its cache by ``skew`` where ``off`` (a boolean [slots, steps, vocab])
    says."""

    def __init__(self):
        self.calls, self.asked, self.reason = [], [], None
        self.tokens, self.columns, self.value = None, slice(0, COLS), 1.0
        self.gather, self.rank, self.shift, self.skew, self.off = None, 0, 0, 0.0, None
        self.package = f"tests_dsv41_draft_markov_split_kernel_{next(SERIAL)}"

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        slots, cache = args[5], args[9]
        if self.gather is not None:
            call = dict(zip(NAMES, args))
            gathered = self.gather(call["logits"], -1)
            calls = [{**call, "logits": gathered[..., p * COLS : (p + 1) * COLS]} for p in range(TP)]
            out = DEEPSEEK_V41_DRAFT_MARKOV_SPLIT.reference.reference(calls, self.rank)
            rows = (
                out["cache"]
                if self.off is None
                else torch.where(self.off, out["cache"] + self.skew, out["cache"])
            )
            cache.copy_(rows)
            kwargs["tokens"].copy_((out["tokens"] + self.shift) % VOCAB)
            return kwargs["tokens"]
        for r, s in (slots >= 0).nonzero().tolist():
            cache[slots[r, s], s, self.columns] = self.value
        kwargs["tokens"].copy_(self.tokens)
        return kwargs["tokens"]

    def serving(self, *args, **kwargs):
        """The kernel that serves the call (aklr's Python builders' metadata), else the reason."""
        self.asked.append((args, kwargs))
        if self.reason is not None:
            return self.reason
        return SimpleNamespace(misc={"module_name": f"{self.package}.kernel"})


def _install(monkeypatch, module):
    parts = module.__name__.split(".")
    for i in range(1, len(parts)):
        name = ".".join(parts[:i])
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(sys.modules[".".join(parts[:-1])], parts[-1], module, raising=False)


@pytest.fixture
def vllm(monkeypatch):
    """vLLM as the route reads it: TP 4, --monokernel on gfx950 (its fused steps on, gfx942's LM head off), no graph
    being captured, its fused steps taking up to FUSED requests and nothing else in the way (``why_not`` None), no step
    watch registered. vLLM's fused steps (``original``) write ``tokens`` and whole cache rows of ``value``, and are
    counted in ``own``; for more requests they do nothing and return False, and the speculator's loop runs the step.
    Its TP group gathers a tensor of every rank (``gathered``), the other ranks' as this one's moved by their distance.
    The draft head's logits answer ``head`` (None: vLLM's head), their calls in ``heads``."""
    api.forget()
    state = SimpleNamespace(
        mono=True, gfx942=False, capturing=False, why_not=None, world_size=TP, own=[], tokens=None, value=1.0,
        asked=[], gathered=[],
    )  # fmt: skip

    def gather(tensor, dim=-1):
        return torch.cat([tensor + (p - tp.rank_in_group) for p in range(TP)], dim)

    def all_gather(tensor, dim=-1):
        state.gathered.append(tensor)
        return gather(tensor, dim)

    def why_not(spec, num_reqs):
        state.asked.append(num_reqs)
        return f"{num_reqs} requests" if not 1 <= num_reqs <= FUSED else state.why_not

    tp = SimpleNamespace(rank_in_group=0, world_size=TP, cpu_group=None, all_gather=all_gather)
    state.tp, state.gather = tp, gather
    distributed = types.ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: tp
    ops = types.ModuleType("vllm.models.deepseek_v41.amd.ops")
    ops.monokernel_cdna3_or_4 = lambda: state.mono
    ops.enabled = lambda: state.gfx942
    fused = types.ModuleType("vllm.models.deepseek_v41.amd.ops.fused_markov")
    vars(fused).update({"_why_not": why_not, "MAX_ROWS_GFX950": FUSED})
    for module in (distributed, ops, fused):
        _install(monkeypatch, module)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state.capturing)

    def fused_steps(spec, num_reqs, head_hidden):
        state.own.append(num_reqs)
        if num_reqs > FUSED:
            return False
        slots = spec.sample_idx_mapping[: num_reqs * STEPS].view(num_reqs, STEPS)
        for r, s in (slots >= 0).nonzero().tolist():
            spec.draft_logits.values[slots[r, s], s] = state.value
        spec.draft_tokens[:num_reqs] = state.tokens
        return True

    monkeypatch.setattr(api, "original", lambda route: fused_steps)
    monkeypatch.setattr(plugin, "AFTER_STEP", [])
    state.head, state.heads = None, []

    def head_logits(model, head_hidden, rows, cpu_group):
        state.heads.append((model, head_hidden, rows, cpu_group))
        return state.head

    monkeypatch.setattr(draft_head, "logits", head_logits)
    yield state
    api.forget()


@pytest.fixture
def op(monkeypatch, vllm):
    """The op, and the setups its kernel's runtime was asked for (``setups``; ``fails`` makes them fail)."""
    fake = Op()
    fake.setups, fake.fails = [], False

    def setup(cpu_group, rank, world, device):
        fake.setups.append((rank, world, device))
        if fake.fails:
            return None
        # a group state as the route reads it: its CPU group, and what the fail-stop's watch copies its word with
        return SimpleNamespace(cpu_group=cpu_group, hip=None, failed_word=0, peer_table=torch.zeros(1))

    runtime = types.ModuleType(f"{fake.package}.runtime")
    runtime.setup = setup
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    monkeypatch.setattr(api, "deepseek_v41_draft_markov_split", fake)
    fake.tokens = vllm.tokens = torch.arange(REQS * STEPS).view(REQS, STEPS)
    return fake


class Processor:
    """vLLM's LogitsProcessor as the route reads it: its calls, and each row's logits on this rank's columns."""

    def __init__(self):
        self.soft_cap, self.scale, self.logits_as_input, self.org_vocab_size = None, 1.0, False, VOCAB
        self.calls = []

    def __call__(self, lm_head, hidden, skip_gather=False):
        self.calls.append((lm_head, hidden, skip_gather))
        return hidden[:, :1].expand(-1, COLS).to(BF16) * torch.arange(COLS, dtype=BF16)


class Speculator(SimpleNamespace):
    """vLLM's DSparkSpeculator as a key: hashed by identity, weakly referenced."""

    __hash__ = object.__hash__


def speculator(reqs=REQS, **changed):
    """vLLM's DSparkSpeculator with DeepSeek-V4.1-Flash's draft, as the route reads it: STEPS draft steps, SLOTS
    request slots, the request r of ``reqs`` in slot (5 - r) % SLOTS (greedy: temperature 0), this rank's LM head
    columns the first COLS; ``norms`` lists what the draft's final norm was handed."""
    norms = []

    def norm(hidden):
        norms.append(hidden)
        return hidden + 1

    lm_head = SimpleNamespace(
        tp_size=TP,
        org_vocab_size=VOCAB,
        num_embeddings_per_partition=COLS,
        shard_indices=SimpleNamespace(org_vocab_start_index=0),
    )
    markov = SimpleNamespace(
        markov_w1=SimpleNamespace(weight=torch.randn(VOCAB, RANK).to(BF16)),
        markov_w2=SimpleNamespace(weight=torch.randn(VOCAB, RANK).to(BF16)),
    )
    model = SimpleNamespace(
        model=SimpleNamespace(markov_head=markov, norm=norm), lm_head=lm_head, logits_processor=Processor()
    )
    mapping = torch.full((SLOTS * STEPS,), -1, dtype=torch.int64)
    mapping[: reqs * STEPS] = ((5 - torch.arange(reqs)) % SLOTS).repeat_interleave(STEPS)
    spec = Speculator(
        model=model,
        num_speculative_steps=STEPS,
        sample_indices=torch.arange(SLOTS * STEPS) % TOKENS,
        input_buffers=SimpleNamespace(input_ids=torch.arange(TOKENS, dtype=torch.int32)),
        sample_idx_mapping=mapping,
        sample_pos=torch.arange(SLOTS * STEPS, dtype=torch.int64) + 1,
        temperature=torch.zeros(SLOTS),
        seeds=torch.arange(SLOTS, dtype=torch.int64),
        draft_logits=SimpleNamespace(values=torch.zeros(SLOTS, STEPS, VOCAB, dtype=BF16), row_mapping=None),
        draft_tokens=torch.zeros(SLOTS, STEPS, dtype=torch.int64),
        use_fp64_gumbel=False,
        norms=norms,
        **{"_anchor_idx": torch.arange(SLOTS, dtype=torch.int64) * 2},
    )
    for name, value in changed.items():
        setattr(spec, name, value)
    return spec


def hidden():
    return torch.randn(TOKENS, HIDDEN)


def prepared(vllm, op, reqs):
    """A speculator with ``reqs`` requests; past vLLM's fused steps the op is a correct kernel (the reference's), and
    the draws are fixed, so that no other token comes within the roundings of a step's."""
    if reqs > FUSED:
        torch.manual_seed(reqs)
        op.gather, op.rank = vllm.gather, vllm.tp.rank_in_group
    return speculator(reqs)


def test_the_route_takes_vllms_parameters():
    assert list(inspect.signature(SAMPLE).parameters) == ["spec", "num_reqs", "head_hidden"]


def test_the_contract_states_a_call_a_rank_writing_the_cache_and_the_tokens():
    assert DEEPSEEK_V41_DRAFT_MARKOV_SPLIT.ranks == "tp_size"
    assert DEEPSEEK_V41_DRAFT_MARKOV_SPLIT.mutable_inputs == ("cache",)
    assert tuple(DEEPSEEK_V41_DRAFT_MARKOV_SPLIT.outputs) == ("tokens",)


def changed(vllm, case):
    spec = speculator()
    model = spec.model
    if case == "no_monokernel":
        vllm.mono = False
    elif case == "gfx942":
        vllm.gfx942 = True
    elif case == "one_rank":
        vllm.tp.world_size = 1
    elif case == "head_not_split":
        model.lm_head.tp_size = 1
    elif case == "padded_vocabulary":
        model.lm_head.org_vocab_size = VOCAB - 3
    elif case == "soft_cap":
        model.logits_processor.soft_cap = 30.0
    elif case == "scale":
        model.logits_processor.scale = 0.5
    elif case == "greedy_drafts":
        spec.draft_logits = None
    elif case == "batch_sharded_cache":
        spec.draft_logits.row_mapping = torch.zeros(SLOTS, dtype=torch.int32)
    elif case == "fp64_noise":
        spec.use_fp64_gumbel = True
    return spec


@pytest.mark.parametrize(
    "case",
    [
        "no_monokernel",
        "gfx942",
        "one_rank",
        "head_not_split",
        "padded_vocabulary",
        "soft_cap",
        "scale",
        "greedy_drafts",
        "batch_sharded_cache",
        "fp64_noise",
    ],
)
def test_a_draft_that_is_not_the_ops_goes_back_to_vllm_untouched(vllm, op, case):
    """vLLM's fused steps off, gfx942's padded draft LM head, one rank, an LM head not split over the group, a padded
    vocabulary, logits scaled or capped, no draft logits cache or a batch-sharded one, float64 noise: declined before
    anything of the step runs."""
    spec = changed(vllm, case)
    assert SAMPLE(spec, REQS, hidden()) is FallbackReason.OUT_OF_CONTRACT
    assert spec.model.logits_processor.calls == [] and op.asked == [] and op.calls == [] and vllm.own == []


@pytest.mark.parametrize("reqs", [REQS, WIDE])
def test_a_step_vllms_fused_steps_decline_goes_back_to_vllm_untouched(vllm, op, reqs):
    """Where vLLM's fused steps would run its loop for another reason than the request count (a draft watermarker,
    the confidence head, ...), so does the route: vLLM's reasons are asked of at most the requests they take."""
    vllm.why_not = "a draft watermarker"
    spec = speculator(reqs)
    assert SAMPLE(spec, reqs, hidden()) is FallbackReason.OUT_OF_CONTRACT
    assert spec.model.logits_processor.calls == [] and op.asked == [] and op.calls == [] and vllm.own == []
    assert vllm.asked == [min(reqs, FUSED)]


def test_the_op_gets_this_ranks_columns_and_vllms_buffers(vllm, op):
    """The draft LM head's logits of the step's sampled rows on this rank's columns (the gather left out), the Markov
    weights, vLLM's input ids, anchors, slots and positions of the requests, its temperatures, seeds and draft
    logits cache, and its draft tokens to write: vLLM's own tensors, no copy."""
    spec, head_hidden = speculator(), hidden()
    SAMPLE(spec, REQS, head_hidden)
    SAMPLE(spec, REQS, head_hidden)
    assert len(op.calls) == 2
    args, kwargs = op.calls[1]
    (lm_head, normed, skip_gather), sampled = spec.model.logits_processor.calls[-1], spec.norms[-1]
    assert lm_head is spec.model.lm_head and skip_gather and torch.equal(normed, sampled + 1)
    assert torch.equal(sampled, head_hidden[spec.sample_indices[: REQS * STEPS]])
    logits, embed, proj, input_ids, anchor_idx, slots, positions, temperature, seeds, cache = args
    assert logits.shape == (REQS, STEPS, COLS)
    markov = spec.model.model.markov_head
    assert embed is markov.markov_w1.weight and proj is markov.markov_w2.weight
    assert input_ids is spec.input_buffers.input_ids
    for view, buffer, shape in (
        (anchor_idx, vars(spec)["_anchor_idx"], (REQS,)),
        (slots, spec.sample_idx_mapping, (REQS, STEPS)),
        (positions, spec.sample_pos, (REQS, STEPS)),
        (kwargs["tokens"], spec.draft_tokens, (REQS, STEPS)),
    ):
        assert view.shape == shape and view.data_ptr() == buffer.data_ptr()
    assert temperature is spec.temperature and seeds is spec.seeds and cache is spec.draft_logits.values
    assert kwargs["tp_size"] == TP


def test_the_first_call_of_a_request_count_runs_vllms_steps_after_the_op_and_keeps_theirs(vllm, op):
    """The first eager call of a request count runs the op, then vLLM's fused steps on the same step, whose tokens
    and cache rows stand; the peer memory is set up once, over vLLM's TP group."""
    spec = speculator()
    assert SAMPLE(spec, REQS, hidden()) is True
    assert len(op.calls) == 1 and vllm.own == [REQS]
    assert op.setups == [(0, TP, torch.device("cpu"))]
    assert torch.equal(spec.draft_tokens[:REQS], vllm.tokens)


def test_once_checked_the_op_serves_the_steps_alone(vllm, op):
    """A request count whose first call agreed: every later call is the op's alone, captured into graphs too."""
    spec = speculator()
    SAMPLE(spec, REQS, hidden())
    vllm.capturing = True
    assert SAMPLE(spec, REQS, hidden()) is True
    vllm.capturing = False
    assert SAMPLE(spec, REQS, hidden()) is True
    assert len(op.calls) == 3 and vllm.own == [REQS] and len(op.setups) == 1


@pytest.mark.parametrize("reqs", [REQS, WIDE])
def test_a_graph_captured_before_a_request_counts_check_keeps_vllms_steps(vllm, op, reqs):
    """Without the first call's verdict a capture keeps vLLM's steps: its replays run no check."""
    vllm.capturing = True
    spec = prepared(vllm, op, reqs)
    assert SAMPLE(spec, reqs, hidden()) is FallbackReason.NOT_WARMED
    assert spec.model.logits_processor.calls == [] and op.asked == [] and op.calls == [] and op.setups == []


def test_once_checked_the_op_gets_the_draft_heads_logits(vllm, op):
    """The first call checks the op on vLLM's head's logits, then asks the draft head once (its copy made and its
    call warmed at an eager call); later calls hand the op the draft head's logits, vLLM's head left out."""
    spec, head_hidden = speculator(), hidden()
    vllm.head = torch.full((REQS * STEPS, COLS), 3.0, dtype=BF16)
    SAMPLE(spec, REQS, head_hidden)
    assert len(spec.model.logits_processor.calls) == 1
    ((model, taken_hidden, rows, cpu_group),) = vllm.heads
    assert model is spec.model and taken_hidden is head_hidden and cpu_group is vllm.tp.cpu_group
    assert rows.data_ptr() == spec.sample_indices.data_ptr() and rows.shape == (REQS * STEPS,)
    assert not torch.equal(op.calls[0][0][0], vllm.head.view(REQS, STEPS, COLS))
    vllm.capturing = True
    assert SAMPLE(spec, REQS, head_hidden) is True
    assert len(spec.model.logits_processor.calls) == 1 and len(vllm.heads) == 2
    assert torch.equal(op.calls[1][0][0], vllm.head.view(REQS, STEPS, COLS))


def test_where_the_draft_head_declines_the_op_gets_vllms_heads_logits(vllm, op):
    spec = speculator()
    SAMPLE(spec, REQS, hidden())
    SAMPLE(spec, REQS, hidden())
    assert len(vllm.heads) == 2 and len(spec.model.logits_processor.calls) == 2 and len(op.calls) == 2


def test_a_request_count_left_to_vllms_steps_never_asks_the_draft_head(vllm, op):
    op.tokens = vllm.tokens + 1
    spec = speculator()
    SAMPLE(spec, REQS, hidden())
    SAMPLE(spec, REQS, hidden())
    assert vllm.heads == []


def test_other_tokens_than_vllms_keep_the_request_count_on_vllms_steps(vllm, op, caplog):
    """The op's tokens differ from vLLM's fused steps' at the first call: vLLM's stand, and so do its steps after."""
    op.tokens = vllm.tokens + 1
    spec = speculator()
    with caplog.at_level(logging.WARNING):
        assert SAMPLE(spec, REQS, hidden()) is True
    assert "differ from vLLM's fused steps" in caplog.text
    assert torch.equal(spec.draft_tokens[:REQS], vllm.tokens)
    assert SAMPLE(spec, REQS, hidden()) is FallbackReason.INACCURATE
    assert len(op.calls) == 1 and vllm.own == [REQS]


def test_a_request_count_the_op_serves_is_said_once_by_the_first_rank(vllm, op, caplog):
    """The first call that agrees says so as a warning, which shows at any vLLM log level, once a request count and
    on TP rank 0 alone: the verdict is every rank's."""
    spec = speculator()
    with caplog.at_level(logging.WARNING):
        SAMPLE(spec, REQS, hidden())
        SAMPLE(spec, REQS, hidden())
    assert caplog.text.count(f"serves the draft's Markov steps of {REQS} requests") == 1
    caplog.clear()
    api.forget()
    op.calls.clear()
    vllm.own.clear()
    vllm.tp.rank_in_group = 1
    spec = speculator()
    spec.model.lm_head.shard_indices.org_vocab_start_index = COLS
    op.columns = slice(COLS, 2 * COLS)
    with caplog.at_level(logging.WARNING):
        assert SAMPLE(spec, REQS, hidden()) is True
        assert SAMPLE(spec, REQS, hidden()) is True
    assert "aklr" not in caplog.text and len(op.calls) == 2 and vllm.own == [REQS]


def test_a_greedy_requests_cache_row_is_judged_on_this_ranks_columns(vllm, op):
    """vLLM never reads a greedy request's draft logits: the op writes its rank's columns of them, and what vLLM's
    fused steps write in the others is not compared."""
    spec = speculator()
    SAMPLE(spec, REQS, hidden())
    assert SAMPLE(spec, REQS, hidden()) is True


def test_a_sampled_requests_cache_row_is_judged_whole(vllm, op):
    """A sampled request's verification reads its whole cache row: the op must write every column of it as vLLM's
    fused steps do."""
    spec = speculator()
    spec.temperature[5] = 0.7
    SAMPLE(spec, REQS, hidden())
    assert SAMPLE(spec, REQS, hidden()) is FallbackReason.INACCURATE
    api.forget()
    op.columns = slice(None)
    spec = speculator()
    spec.temperature[5] = 0.7
    SAMPLE(spec, REQS, hidden())
    assert SAMPLE(spec, REQS, hidden()) is True


@pytest.mark.parametrize("reqs", [REQS, WIDE])
def test_a_rank_that_does_not_agree_keeps_every_rank_on_vllms_steps(monkeypatch, vllm, op, reqs):
    """The verdict is the ranks': where another rank's check failed, this rank's steps stay with vLLM too."""
    vllm.tp.cpu_group = object()
    said = [None, False]

    def all_gather_object(gathered, obj, group=None):
        gathered[:] = [said.pop(0)] * len(gathered)
        gathered[0] = obj

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: TP)
    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    spec = prepared(vllm, op, reqs)
    SAMPLE(spec, reqs, hidden())
    assert SAMPLE(spec, reqs, hidden()) is FallbackReason.INACCURATE


@pytest.mark.parametrize("reqs", [REQS, WIDE])
def test_a_step_the_dispatcher_declines_goes_back_to_vllm(vllm, op, reqs):
    """The dispatcher's reason, agreed by the ranks, is the route's: the op is not called."""
    op.reason = FallbackReason.NO_WORKLOAD
    spec = prepared(vllm, op, reqs)
    assert SAMPLE(spec, reqs, hidden()) is FallbackReason.NO_WORKLOAD
    assert SAMPLE(spec, reqs, hidden()) is FallbackReason.NO_WORKLOAD
    assert op.calls == [] and vllm.own == [] and len(op.asked) == 1


@pytest.mark.parametrize("reqs", [REQS, WIDE])
def test_peer_memory_that_cannot_be_set_up_keeps_vllms_steps(vllm, op, reqs):
    op.fails = True
    spec = prepared(vllm, op, reqs)
    assert SAMPLE(spec, reqs, hidden()) is FallbackReason.OUT_OF_CONTRACT
    assert op.calls == [] and vllm.own == []


def test_more_requests_than_vllms_fused_steps_take_are_checked_then_left_to_vllms_loop(vllm, op):
    """vLLM runs its speculator's loop for more requests than its fused steps take: the first eager call of such a
    request count runs the op and judges it, then hands vLLM's False back, so that its loop runs the step and its tokens
    and cache rows stand. The judgement reads every rank's columns of the step's logits, gathered over vLLM's TP
    group; the peer memory is set up once, over that group."""
    spec = prepared(vllm, op, WIDE)
    assert SAMPLE(spec, WIDE, hidden()) is False
    assert len(op.calls) == 1 and vllm.own == [WIDE]
    assert op.setups == [(0, TP, torch.device("cpu"))]
    ((args, _),) = op.calls
    assert len(vllm.gathered) == 1 and vllm.gathered[0] is args[0]


def test_once_checked_more_requests_are_the_ops_alone(vllm, op):
    """A request count past vLLM's fused steps whose first call passed: every later call is the op's alone (True:
    vLLM's loop does not run), captured into graphs too, and nothing is gathered for it any more."""
    spec = prepared(vllm, op, WIDE)
    SAMPLE(spec, WIDE, hidden())
    vllm.capturing = True
    assert SAMPLE(spec, WIDE, hidden()) is True
    vllm.capturing = False
    assert SAMPLE(spec, WIDE, hidden()) is True
    assert len(op.calls) == 3 and vllm.own == [WIDE] and len(vllm.gathered) == 1 and len(op.setups) == 1


@pytest.mark.parametrize("temperature", [0.0, 0.7, -1.5])
def test_more_requests_are_judged_by_the_contract_not_by_vllms_bits(vllm, op, caplog, temperature):
    """vLLM's loop takes each bias from a GEMM whose float32 sums have no fixed order, so its bits are no target:
    a correct kernel's tokens and cache rows (the reference's), greedy or sampled, are the op's from the first call,
    said once by TP rank 0."""
    spec = prepared(vllm, op, WIDE)
    spec.temperature[:] = temperature
    with caplog.at_level(logging.WARNING):
        SAMPLE(spec, WIDE, hidden())
        assert SAMPLE(spec, WIDE, hidden()) is True
    assert caplog.text.count(f"serves the draft's Markov steps of {WIDE} requests") == 1


def test_tokens_off_the_contract_keep_more_requests_on_vllms_loop(vllm, op, caplog):
    """Draft tokens that are not a largest score of their step within the roundings' bound: the request count stays
    on vLLM's loop, said by TP rank 0."""
    spec = prepared(vllm, op, WIDE)
    op.shift = VOCAB // 2
    with caplog.at_level(logging.WARNING):
        assert SAMPLE(spec, WIDE, hidden()) is False
    assert "off the op's contract" in caplog.text
    assert SAMPLE(spec, WIDE, hidden()) is FallbackReason.INACCURATE
    assert len(op.calls) == 1 and vllm.own == [WIDE]


def test_a_sampled_requests_row_off_the_contract_keeps_more_requests_on_vllms_loop(vllm, op):
    """A sampled request's verification reads its whole cache row: one column of it off the step's logits past the
    roundings' bound, another rank's too, fails the check."""
    spec = prepared(vllm, op, WIDE)
    spec.temperature[5] = 0.7
    op.off, op.skew = torch.zeros(SLOTS, STEPS, VOCAB, dtype=torch.bool), 64.0
    op.off[5, 2, VOCAB - 1] = True
    SAMPLE(spec, WIDE, hidden())
    assert SAMPLE(spec, WIDE, hidden()) is FallbackReason.INACCURATE


def test_a_greedy_requests_other_columns_are_not_judged_past_vllms_fused_steps(vllm, op):
    """vLLM never reads a greedy request's draft logits: past this rank's columns they may be anything (in the slots
    of the step's requests: all but slot 6)."""
    spec = prepared(vllm, op, WIDE)
    op.off, op.skew = torch.zeros(SLOTS, STEPS, VOCAB, dtype=torch.bool), 64.0
    op.off[:, :, COLS:] = True
    op.off[6] = False
    SAMPLE(spec, WIDE, hidden())
    assert SAMPLE(spec, WIDE, hidden()) is True


def test_a_cache_row_no_request_writes_must_stay_past_vllms_fused_steps(vllm, op):
    """Slot 6 holds none of the step's requests: its rows must be left as they were."""
    spec = prepared(vllm, op, WIDE)
    op.off, op.skew = torch.zeros(SLOTS, STEPS, VOCAB, dtype=torch.bool), 64.0
    op.off[6, 0, 0] = True
    SAMPLE(spec, WIDE, hidden())
    assert SAMPLE(spec, WIDE, hidden()) is FallbackReason.INACCURATE
