# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DSpark's draft block on a split vocabulary: which samplers' steps keep their shards, when the shards are
gathered into SGLang's step logits, and that the tokens and the gathered logits are SGLang's own."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.plugins.sglang.speculative import dspark_step_logits as dsl

GAMMA, MAX_BS, SHARD, WORLD = 3, 4, 8, 2
VOCAB = SHARD * WORLD - 2  # the last rank's shard is padded


class Gather:
    """A VocabGather of two ranks whose peer holds this rank's shard, negated; it logs the shapes it gathers."""

    def __init__(self):
        self.calls = []

    def __call__(self, local):
        self.calls.append(tuple(local.shape))
        return torch.cat([local, -local], dim=1)


class Sampler(SimpleNamespace):
    """Weakly referenced by the module, as SGLang's sampler object is."""

    __hash__ = object.__hash__


def tail(*, greedy_draft=False, sharded=True, megakernel=False):
    """A draft graph's tail on rank 0 of two, as the routes read it."""
    return Sampler(
        gamma=GAMMA,
        max_bs=MAX_BS,
        greedy_draft=greedy_draft,
        _megakernel_steps=(lambda bs: None) if megakernel else None,
        markov_head=SimpleNamespace(
            vocab_shard=SimpleNamespace(start=0, gather=Gather()) if sharded else None
        ),
        step_logits=torch.full((MAX_BS, GAMMA, VOCAB), 7.0),
    )


@pytest.fixture
def sglang(monkeypatch):
    """SGLang's parallel context: TP without DP attention unless ``attn_dp_enabled`` is set."""
    state = SimpleNamespace(attn_dp_enabled=False)
    context = ModuleType("sglang.srt.runtime_context")
    context.get_parallel = lambda: state
    monkeypatch.setitem(sys.modules, context.__name__, context)
    monkeypatch.delenv(dsl.ENV_STEP_LOGITS, raising=False)
    monkeypatch.setattr(dsl, "_running", None)
    return state


def run_block(sampler_, body=lambda: None):
    """SGLang running the tail's block, as the route wraps it; returns what was running inside."""
    seen = []

    def orig(self, model_hidden, sample_hidden, anchor, bs):
        seen.append(dsl._running)
        body()
        return "sglang's block"

    assert dsl._markov_block(orig, sampler_, None, None, None, 2) == "sglang's block"
    assert dsl._running is None
    return seen[0]


def test_a_tail_that_keeps_step_logits_on_a_split_vocabulary_keeps_its_shards(sglang):
    assert isinstance(run_block(tail()), dsl._Shards)


@pytest.mark.parametrize(
    "refused",
    [
        pytest.param({"greedy_draft": True}, id="a greedy draft keeps no logits"),
        pytest.param({"sharded": False}, id="the vocabulary is whole"),
        pytest.param({"megakernel": True}, id="a megakernel sampler writes step logits itself"),
    ],
)
def test_other_tails_run_sglangs_steps(sglang, refused):
    assert run_block(tail(**refused)) is None


def test_with_dp_attention_the_steps_are_sglangs(sglang):
    """The gather after the draft is a collective, and DP ranks hold different rows."""
    sglang.attn_dp_enabled = True
    assert run_block(tail()) is None


def test_the_switch_turns_the_steps_back_to_sglangs(sglang, monkeypatch):
    monkeypatch.setenv(dsl.ENV_STEP_LOGITS, "0")
    assert run_block(tail()) is None
    monkeypatch.setenv(dsl.ENV_STEP_LOGITS, "off")
    with pytest.raises(ValueError, match="expected '1' or '0'"):
        run_block(tail())


def build(sampler_, factory):
    """SGLang building the sampler's megakernel steps, as the route wraps it."""

    def orig(self, megakernel_sampler):
        self._megakernel_steps = megakernel_sampler()
        return self._megakernel_steps

    return dsl._build_megakernel_steps(orig, sampler_, factory)


def test_a_megakernel_sampler_built_for_a_taken_tail_gets_its_shards_by_row(sglang):
    sampler_ = tail()
    sampler_._megakernel_steps = None
    got = []
    build(
        sampler_, lambda: got.append(dsl.megakernel_shards(SHARD, torch.float32, "cpu")) or (lambda bs: None)
    )
    (rows,) = got
    assert rows.shape == (MAX_BS, GAMMA, SHARD)
    # the megakernel's steps write what a sampled accept's gather reads: one buffer
    rows[1, 2, 3] = 5.0
    shards = dsl._SHARDS[sampler_]
    assert shards.local[2, 1, 3] == 5.0
    # and the batch sizes the megakernel leaves to SGLang's block keep their shards too
    assert run_block(sampler_) is shards
    propose(sampler_, SimpleNamespace(is_all_greedy=False), bs=2)
    assert sampler_.step_logits[1, 2, 3] == 5.0 and sampler_.step_logits[1, 2, SHARD + 3] == -5.0


@pytest.mark.parametrize("refused", ["a greedy draft", "a whole vocabulary", "the switch"])
def test_a_megakernel_sampler_of_another_tail_gets_none(sglang, monkeypatch, refused):
    sampler_ = tail(greedy_draft=refused == "a greedy draft", sharded=refused != "a whole vocabulary")
    sampler_._megakernel_steps = None
    if refused == "the switch":
        monkeypatch.setenv(dsl.ENV_STEP_LOGITS, "0")
    got = []
    build(
        sampler_, lambda: got.append(dsl.megakernel_shards(SHARD, torch.float32, "cpu")) or (lambda bs: None)
    )
    assert got == [None]
    assert run_block(sampler_) is None


def test_outside_a_build_no_shards_are_handed_out(sglang):
    assert dsl.megakernel_shards(SHARD, torch.float32, "cpu") is None


def step_args(logits_out, head):
    return dict(
        hidden_states=None, state=None, temperatures=None, noise=None, step=0, logits_out=logits_out
    ), head


@pytest.mark.parametrize(
    "case", ["no tail is running", "the step keeps no logits", "the vocabulary is whole"]
)
def test_a_step_outside_a_taken_tail_is_sglangs(sglang, monkeypatch, case):
    head = SimpleNamespace(vocab_shard=object() if case != "the vocabulary is whole" else None)
    logits_out = None if case == "the step keeps no logits" else torch.zeros(2, VOCAB)
    if case != "no tail is running":
        monkeypatch.setattr(dsl, "_running", dsl._Shards(tail()))
    kwargs, head = step_args(logits_out, head)
    orig = lambda *args, **kw: ("sglang's step", args, kw)  # noqa: E731
    name, args, passed = dsl._draft_step(orig, head, "prev", "base", **kwargs)
    assert name == "sglang's step" and args == (head, "prev", "base") and passed == kwargs


def proposal(sampler_, *, folded=True):
    proposer = SimpleNamespace(_draft_sampler=sampler_)
    made = SimpleNamespace(
        folded=folded, draft_block=SimpleNamespace(corrected_logits=sampler_.step_logits[:2])
    )
    return proposer, lambda self, **kwargs: made


def propose(sampler_, sampling_info, *, bs=2, folded=True):
    proposer, orig = proposal(sampler_, folded=folded)
    return dsl._propose(
        orig,
        proposer,
        batch=None,
        draft_input=None,
        verify_window=None,
        bs=bs,
        device="cpu",
        target_model=None,
        sampling_info=sampling_info,
    )


def taken(sampler_):
    """The tail after its block ran: every step's shard written (step s, row r, column c: s + r/10 + c/100)."""
    shards = run_block(sampler_)
    s, r, c = torch.meshgrid(torch.arange(GAMMA), torch.arange(MAX_BS), torch.arange(SHARD), indexing="ij")
    shards.local = s + r / 10 + c / 100
    shards.gather = sampler_.markov_head.vocab_shard.gather
    return shards


@pytest.mark.parametrize("sampling_info", [SimpleNamespace(is_all_greedy=False)], ids=["a sampled row"])
def test_a_step_with_a_sampled_row_gathers_the_shards_into_sglangs_step_logits(sglang, sampling_info):
    sampler_ = tail()
    shards = taken(sampler_)
    propose(sampler_, sampling_info, bs=2)
    whole = torch.cat([shards.local, -shards.local], dim=2)[:, :, :VOCAB]  # [gamma, rows, vocab]
    assert torch.equal(sampler_.step_logits[:2], whole[:, :2].transpose(0, 1))
    # the rows past the batch are not the step's
    assert torch.equal(sampler_.step_logits[2:], torch.full((MAX_BS - 2, GAMMA, VOCAB), 7.0))
    assert sampler_.markov_head.vocab_shard.gather.calls == [(2, SHARD)] * GAMMA


@pytest.mark.parametrize(
    "sampling_info", [SimpleNamespace(is_all_greedy=True), None], ids=["every row greedy", "no sampling info"]
)
def test_an_all_greedy_step_gathers_nothing(sglang, sampling_info):
    """SGLang's accept reads no draft logits of such a step; what it never wrote is zero, not uninitialized."""
    sampler_ = tail()
    taken(sampler_)
    propose(sampler_, sampling_info)
    assert sampler_.markov_head.vocab_shard.gather.calls == []
    assert not sampler_.step_logits.any()
    # zeroed once: a sampled step's logits stay until the next sampled step
    propose(sampler_, SimpleNamespace(is_all_greedy=False))
    kept = sampler_.step_logits.clone()
    propose(sampler_, sampling_info)
    assert torch.equal(sampler_.step_logits, kept)


def test_a_proposal_that_did_not_run_the_tail_is_left_alone(sglang):
    """The eager block wrote its own logits through SGLang's steps."""
    sampler_ = tail()
    taken(sampler_)
    propose(sampler_, SimpleNamespace(is_all_greedy=False), folded=False)
    assert torch.equal(sampler_.step_logits, torch.full((MAX_BS, GAMMA, VOCAB), 7.0))


def test_a_proposal_of_a_tail_on_sglangs_steps_is_left_alone(sglang):
    sampler_ = tail(greedy_draft=True)
    run_block(sampler_)
    propose(sampler_, SimpleNamespace(is_all_greedy=False))
    assert torch.equal(sampler_.step_logits, torch.full((MAX_BS, GAMMA, VOCAB), 7.0))


class PeerGather:
    """SGLang's VocabGather on rank 0 of two ranks of one process: the peer's halves are given."""

    def __init__(self, peer_local, peer_partial):
        self.peer_local, self.peer_partial = peer_local, peer_partial

    def __call__(self, local):
        return torch.cat([local, self.peer_local], dim=1)

    def gather_stacked(self, partial):
        return torch.cat([partial, self.peer_partial], dim=0)


@pytest.mark.gfx950
@pytest.mark.parametrize(
    "temperatures", [(0.0, 0.0, 0.0, 0.0, 0.0), (0.7, 0.0, 1.3, 0.2, 1.0)], ids=["greedy", "mixed"]
)
@pytest.mark.parametrize("step", [0, 1])
@pytest.mark.parametrize("step_dtype", [torch.float32, torch.bfloat16], ids=["fp32 logits", "bf16 logits"])
def test_a_steps_tokens_and_gathered_logits_are_sglangs(monkeypatch, temperatures, step, step_dtype):
    """Two ranks of one process: against SGLang's own step on rank 0 (shard stored, row gathered, token picked
    from the row), the step here returns the same tokens and, once gathered, the same step logits, bit for bit;
    in either dtype a Markov head keeps its step logits in (DeepSeek-V4.1's are bf16)."""
    from sglang.kernels.ops.speculative.dspark import markov_sample

    device = torch.device("cuda")
    rows, shard, gamma = len(temperatures), 4096 + 512, 2
    vocab = 2 * shard - 8
    widths = (shard, vocab - shard)
    generator = torch.Generator(device="cpu").manual_seed(step)
    temps = torch.tensor(temperatures, dtype=torch.float32, device=device)
    noise = SimpleNamespace(key=0x1234_5678_9ABC, offset=torch.tensor([3], dtype=torch.int64, device=device))
    base = [torch.randn(rows, shard, generator=generator).to(device, torch.bfloat16) for _ in range(2)]
    bias = [torch.randn(rows, w, generator=generator).to(device, torch.bfloat16) for w in widths]
    # a tie across the ranks in row 0, and one inside the peer's shard in row 1: the lowest id wins
    for rank in range(2):
        base[rank][0, 5], bias[rank][0, 5] = 30.0, 0.0
    base[1][1, 7] = base[1][1, 9] = 31.0
    bias[1][1, 7] = bias[1][1, 9] = 0.0
    common = dict(temperatures=temps, key=noise.key, offset=noise.offset, step=step, step_dtype=step_dtype)

    # the peer's (rank 1's) halves of both exchanges
    peer_local = torch.empty(rows, shard, device=device, dtype=step_dtype)
    markov_sample._launch_partial(
        base[1], bias[1], width=widths[1], store=peer_local, has_sampled_rows=None, select=False, **common
    )
    peer_partial = markov_sample._launch_partial(
        base[1], bias[1], width=widths[1], store=None, has_sampled_rows=None, vocab_start=shard, **common
    )
    gather = PeerGather(peer_local, peer_partial)

    sglangs_logits = torch.empty(rows, vocab, device=device, dtype=step_dtype)
    sglangs = markov_sample.MarkovSampleStep.triton(
        base_logits=base[0],
        bias=bias[0],
        vocab_start=0,
        gather=gather.gather_stacked,
        gather_logits=gather,
        logits_out=sglangs_logits,
        **common,
    )

    shards = dsl._Shards(SimpleNamespace(gamma=gamma, max_bs=rows + 1))
    head = SimpleNamespace(
        vocab_shard=SimpleNamespace(start=0, gather=gather),
        step_bias=lambda prev, *, hidden_states, state: (bias[0], state),
        step_logits_dtype=lambda dtype: step_dtype,
    )
    monkeypatch.setattr(dsl, "_running", shards)
    tokens, _ = dsl._draft_step(
        None,
        head,
        None,
        base[0],
        hidden_states=None,
        state=None,
        temperatures=temps,
        noise=noise,
        step=step,
        logits_out=torch.empty(0),
    )
    assert torch.equal(tokens, sglangs)
    if not any(temperatures):
        assert tokens[:2].tolist() == [5, shard + 7]

    step_logits = torch.full((rows + 1, gamma, vocab), float("nan"), device=device, dtype=step_dtype)
    shards.settle(step_logits, rows, greedy=False)
    assert torch.equal(step_logits[:rows, step], sglangs_logits)
    assert step_logits[rows].isnan().all()
