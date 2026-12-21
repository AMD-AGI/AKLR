# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DSpark's verify logits kept on the TP ranks' shards (speculative/dspark's api, its verify logits routes, sglang
1.0.0), on stand-ins of sglang's modules, of its logits processor and of its verify epilogue: which captures keep a
graph's logits on the shards, and which steps gather them back before sglang reads them; the tail's argmax as the
one-launch dspark op where the TP group is torch.distributed's default group, and sglang's own argmax of the gathered
logits where the op does not serve."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.speculative.dspark import api

_VERIFY = "sglang.srt.speculative.dspark_components.dspark_verify"
ROUTES = {declared.target: declared.route for declared in hook.routes()}
EPILOGUE_INIT = ROUTES[f"{_VERIFY}.DsparkVerifyEpilogue.__init__"]
GET_LOGITS = ROUTES["sglang.srt.layers.logits_processor.LogitsProcessor._get_logits"]
CAPTURE_HOOK = ROUTES[f"{_VERIFY}.DsparkVerifyEpilogue.capture_hook"]
ARGMAX = ROUTES[f"{_VERIFY}.sampling_argmax"]
BEGIN_STATIC_STEP = ROUTES[f"{_VERIFY}.DsparkVerifyEpilogue.begin_static_step"]
FORWARD_PREPARED_VERIFY = ROUTES[f"{_VERIFY}.TargetVerifyExecutor._forward_prepared_verify"]
SHARD_ARGMAX = api.shard_argmax

# a verify graph's rows, the hidden size, and a vocabulary split over two TP ranks (this one rank 0)
ROWS, HIDDEN, VOCAB, WORLD = 4, 8, 16, 2
SGLANG_S = object()  # what sglang's own call returns


@pytest.fixture
def sglang(monkeypatch):
    """sglang 1.0.0's modules the step imports, TP over two ranks without DP attention, outside a graph capture; the
    logits processor's module, whose ``_use_aiter_lm_head`` the setter ``aiter_lm_head`` sets (gfx1250's head)."""
    group = SimpleNamespace(world_size=WORLD, rank_in_group=0)
    runtime = ModuleType("sglang.srt.runtime_context")
    runtime.get_parallel = lambda: SimpleNamespace(attn_dp_enabled=False, tp_group=group)
    logits = ModuleType("sglang.srt.layers.logits_processor")
    vars(logits).update(
        should_apply_lm_head_quant_method=lambda lm_head, method: False,
        cast_to_float32_logits=lambda gathered, out: out.copy_(gathered.float()),
        _use_aiter_lm_head=False,
    )
    for module in (runtime, logits):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    state = SimpleNamespace(capturing=False, logits=logits)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state.capturing)
    # the best of the ranks' bests: rank 0's argmax here
    monkeypatch.setattr(api, "shard_argmax", lambda shard, **kwargs: shard.float().argmax(dim=-1))
    # the process built DeepSeek-V4.1-Flash
    monkeypatch.setattr(api, "serves_flash", lambda: True)
    return state


def processor(module, **attrs):
    """sglang's LogitsProcessor of a plain bf16 head, gathering its logits over the TP group."""
    cls = type("LogitsProcessor", (), {"__module__": module.__name__})
    proc = cls()
    vars(proc).update(
        do_tensor_parallel_all_gather=True,
        use_attn_tp_group=False,
        do_tensor_parallel_all_gather_dp_attn=False,
        use_tp_lm_head_all_to_all=False,
        logit_scale=None,
        final_logit_softcapping=None,
        use_fp32_lm_head=False,
        use_fp32_lm_head_output=False,
        rl_on_policy_target=None,
        vocab_size=VOCAB,
        defer_verify_gather=False,
        sharded_verify=False,
        # every rank's shard alike: this rank's twice
        _logits_gatherer=lambda shard: torch.cat([shard] * WORLD, dim=1),
    )
    vars(proc).update(attrs)
    return proc


def epilogue():
    """A DsparkVerifyEpilogue built through the step, its static graphs' accept the fused greedy tail."""
    # the epilogue's own fields and its check of a batch size, as the step reads them
    built = SimpleNamespace(
        simulate_fold=False,
        _fused_accept_tail=True,
        _accept_tail_bs=(1, 0),
        _serves_accept_tail=lambda bs: True,
    )
    EPILOGUE_INIT(
        lambda self, **kwargs: None,
        built,
        max_bs=ROWS,
        verify_num_draft_tokens=ROWS,
        device="cpu",
        tp_sync=None,
    )
    return built


def target_verify():
    return SimpleNamespace(is_target_verify=lambda: True)


def capture_logits(state, proc, eager_runs=1):
    """The eager runs, then the capture, of a target-verify graph's logits: what the capture returns, and the
    graph's float32 logits buffer."""
    torch.manual_seed(0)
    lm_head = SimpleNamespace(
        weight=torch.randn(VOCAB // WORLD, HIDDEN, dtype=torch.bfloat16),
        tp_size=WORLD,
        shard_indices=SimpleNamespace(org_vocab_start_index=0),
        quant_method=None,
    )
    hidden = torch.randn(ROWS, HIDDEN, dtype=torch.bfloat16)
    buf = torch.full((ROWS, VOCAB), float("nan"))
    metadata = SimpleNamespace(forward_mode=target_verify(), next_token_logits_buffer=buf)
    for _ in range(eager_runs):
        GET_LOGITS(lambda *args: SGLANG_S, proc, hidden, lm_head, metadata)
    state.capturing = True
    return GET_LOGITS(lambda *args: SGLANG_S, proc, hidden, lm_head, metadata), buf


@pytest.mark.parametrize(
    ("attrs", "module_attrs", "kept"),
    [
        ({}, {}, True),
        # sglang 1.0.0 leaves a plain gather to a speculative worker that defers it (DFlash's)
        ({"defer_verify_gather": True}, {}, False),
        # a processor that keeps a verify's logits on the shards itself (sglang 1.0.0)
        ({"sharded_verify": True}, {}, False),
        # gfx1250's head is aiter's GEMM (sglang 1.0.0), not the plain matmul the shards are computed with
        ({}, {"_use_aiter_lm_head": True}, False),
        # a megakernel's own target-verify head computes the logits, not the plain matmul
        ({"verify_lm_head": object()}, {}, False),
        # a scale of 1 scales nothing; another one would
        ({"logit_scale": 1.0}, {}, True),
        ({"logit_scale": 0.5}, {}, False),
    ],
    ids=["plain", "deferred_gather", "sharded_verify", "aiter_lm_head", "verify_lm_head", "scale_1", "scale"],
)
def test_a_verify_graph_keeps_its_logits_on_the_shards_only_where_sglang_gathers_them_plainly(
    sglang, attrs, module_attrs, kept
):
    epilogue()
    vars(sglang.logits).update(module_attrs)
    got, buf = capture_logits(sglang, processor(sglang.logits, **attrs))
    assert (got is buf) if kept else (got is SGLANG_S)


def static_step(sglang, *, sampling_info, return_logprob=False):
    """A static verify graph whose tail took its argmax off the shards, then a folded greedy step replaying it:
    the graph's logits buffer after the step."""
    built = epilogue()
    _, buf = capture_logits(sglang, processor(sglang.logits))
    runner = SimpleNamespace(ragged_verify_mode=False, model_runner=SimpleNamespace(is_draft_worker=False))
    out = SimpleNamespace(next_token_logits=buf, hidden_states=torch.zeros(ROWS, HIDDEN))
    batch = SimpleNamespace(batch_size=ROWS, forward_mode=target_verify())

    def tail(self, runner, out, forward_batch, num_tokens):
        # sglang's fused greedy accept tail takes the row argmax of the graph's logits
        ARGMAX(lambda logits: torch.argmax(logits, dim=-1), out.next_token_logits)

    CAPTURE_HOOK(tail, built, runner, out, batch, ROWS)
    sglang.capturing = False
    BEGIN_STATIC_STEP(lambda self, bs, armed: None, built, ROWS, True)
    executor = SimpleNamespace(verify_epilogue=built)
    result = SimpleNamespace(can_run_cuda_graph=True, logits_output=SimpleNamespace(next_token_logits=buf))
    FORWARD_PREPARED_VERIFY(
        lambda self, **kwargs: result,
        executor,
        batch=SimpleNamespace(return_logprob=return_logprob, sampling_info=sampling_info),
        verify_input=None,
        seq_lens_cpu_backup=None,
        seq_lens_sum_backup=None,
    )
    return buf


def test_a_folded_greedy_step_leaves_the_graph_s_logits_on_the_shards(sglang):
    buf = static_step(sglang, sampling_info=SimpleNamespace(has_watermark_candidates=False))
    assert buf.isnan().all()


@pytest.mark.parametrize(
    "step",
    [
        {"sampling_info": SimpleNamespace(has_watermark_candidates=False), "return_logprob": True},
        # sglang 1.0.0's watermark forces the verify chain off the logits after every step, a folded one too
        {"sampling_info": SimpleNamespace(has_watermark_candidates=True)},
    ],
    ids=["logprobs", "watermark"],
)
def test_a_folded_step_that_reads_the_logits_after_its_accept_gathers_them_first(sglang, step):
    buf = static_step(sglang, **step)
    assert not buf.isnan().any()


@pytest.fixture
def ops(sglang, monkeypatch):
    """The step's shard argmax on a stand-in of dspark_shard_argmax, recording its calls; ``one`` is what it returns
    when set (a FallbackReason), else an index of 5 a row."""
    state = SimpleNamespace(calls=[], one=None)

    def one(shard, pad, tp_size):
        state.calls.append((shard, pad, tp_size))
        return torch.full((shard.shape[0],), 5) if state.one is None else state.one

    monkeypatch.setattr(api, "shard_argmax", SHARD_ARGMAX)
    monkeypatch.setattr(api, "dspark_shard_argmax", one)
    return state


@pytest.fixture
def world(monkeypatch):
    """torch.distributed's default group of ``world.size`` ranks (None: not initialized) on ``world.hosts``, this one
    rank 0; the TP group's ranks."""
    state = SimpleNamespace(size=WORLD, hosts=["node"] * WORLD)

    def all_gather_object(out, obj, group=None):
        out[:] = [(host, obj[1]) for host in state.hosts]

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: state.size is not None)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: state.size)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    return state


def capture_tail(sglang, ops, one_in_capture=None):
    """A static verify graph's eager run and capture, its tail taking the row argmax of the graph's logits as sglang's
    fused greedy accept does (sglang's own argmax: ``torch.argmax``); ``one_in_capture``, the op's result in the
    capture. The graph's logits buffer and the tail's argmax."""
    built = epilogue()
    _, buf = capture_logits(sglang, processor(sglang.logits))
    if one_in_capture is not None:
        ops.one = one_in_capture
    runner = SimpleNamespace(ragged_verify_mode=False, model_runner=SimpleNamespace(is_draft_worker=False))
    out = SimpleNamespace(next_token_logits=buf, hidden_states=torch.zeros(ROWS, HIDDEN))
    batch = SimpleNamespace(batch_size=ROWS, forward_mode=target_verify())
    taken = []

    def tail(self, runner, out, forward_batch, num_tokens):
        taken.append(ARGMAX(lambda logits: torch.argmax(logits, dim=-1), out.next_token_logits))

    CAPTURE_HOOK(tail, built, runner, out, batch, ROWS)
    return buf, taken[0]


def test_where_the_tp_group_is_the_default_group_the_tail_s_argmax_is_one_launch(sglang, ops, world):
    buf, argmax = capture_tail(sglang, ops)
    assert buf.isnan().all()
    assert torch.equal(argmax, torch.full((ROWS,), 5))
    # the eager run's warm-up (the group's: every rank's at the graph's rows), then the capture's
    assert len(ops.calls) == 2
    shard, pad, tp_size = ops.calls[1]
    assert shard.shape == (ROWS, VOCAB // WORLD) and (pad, tp_size) == (0, WORLD)


def test_the_eager_runs_before_a_capture_call_the_op_once_at_its_rows(sglang, ops, world):
    epilogue()
    capture_logits(sglang, processor(sglang.logits), eager_runs=2)
    assert len(ops.calls) == 1 and ops.calls[0][0].shape == (ROWS, VOCAB // WORLD)


@pytest.mark.parametrize(
    ("size", "hosts"),
    [(None, ["node"] * WORLD), (2 * WORLD, ["node"] * WORLD), (WORLD, ["node", "other"])],
    ids=["no_default_group", "more_ranks_than_tp", "ranks_on_two_hosts"],
)
def test_where_the_tp_group_is_not_the_default_group_the_graph_s_logits_are_gathered_for_sglang_s_argmax(
    sglang, ops, world, size, hosts
):
    """The op's peer buffer maps the default group's ranks on one host: it is not called."""
    world.size, world.hosts = size, hosts
    buf, argmax = capture_tail(sglang, ops)
    assert not buf.isnan().any()
    assert torch.equal(argmax, torch.argmax(buf, dim=-1))
    assert not ops.calls


def test_rows_the_one_launch_does_not_serve_are_gathered_in_the_graph_for_sglang_s_argmax(sglang, ops, world):
    """Known at the eager run: the capture does not launch the op."""
    ops.one = FallbackReason.NOT_QUALIFIED
    buf, argmax = capture_tail(sglang, ops)
    assert not buf.isnan().any()
    assert torch.equal(argmax, torch.argmax(buf, dim=-1))
    assert len(ops.calls) == 1


def test_a_one_launch_that_falls_back_in_the_capture_gathers_the_graph_s_logits_for_sglang_s_argmax(
    sglang, ops, world
):
    buf, argmax = capture_tail(sglang, ops, one_in_capture=FallbackReason.NOT_WARMED)
    assert not buf.isnan().any()
    assert torch.equal(argmax, torch.argmax(buf, dim=-1))


def test_the_one_launch_takes_the_gathered_row_s_pad(ops):
    shard = torch.zeros(ROWS, VOCAB // WORLD, dtype=torch.bfloat16)
    index = SHARD_ARGMAX(shard, pad=1, ranks=WORLD)
    assert torch.equal(index, torch.full((ROWS,), 5))
    assert len(ops.calls) == 1 and ops.calls[0][1:] == (1, WORLD)
