# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DSpark's verify logits kept on the TP ranks' shards (dspark_verify_logits, sglang 1.0.0), on stand-ins of sglang's
modules, of its logits processor and of its verify epilogue: which captures keep a graph's logits on the shards, and
which steps gather them back before sglang reads them."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.plugins.sglang import hook
from aklr.plugins.sglang.speculative import dspark_verify_logits

_VERIFY = "sglang.srt.speculative.dspark_components.dspark_verify"
ROUTES = {declared.target: declared.route for declared in hook.routes()}
EPILOGUE_INIT = ROUTES[f"{_VERIFY}.DsparkVerifyEpilogue.__init__"]
GET_LOGITS = ROUTES["sglang.srt.layers.logits_processor.LogitsProcessor._get_logits"]
CAPTURE_HOOK = ROUTES[f"{_VERIFY}.DsparkVerifyEpilogue.capture_hook"]
ARGMAX = ROUTES[f"{_VERIFY}.sampling_argmax"]
BEGIN_STATIC_STEP = ROUTES[f"{_VERIFY}.DsparkVerifyEpilogue.begin_static_step"]
FORWARD_PREPARED_VERIFY = ROUTES[f"{_VERIFY}.TargetVerifyExecutor._forward_prepared_verify"]

# a verify graph's rows, the hidden size, and a vocabulary split over two TP ranks (this one rank 0)
ROWS, HIDDEN, VOCAB, WORLD = 4, 8, 16, 2
SGLANG_S = object()  # what sglang's own call returns


@pytest.fixture
def sglang(monkeypatch):
    """sglang 1.0.0's modules the step imports, TP over two ranks without DP attention, outside a graph capture; the
    logits processor's module, whose ``_use_aiter_lm_head`` the setter ``aiter_lm_head`` sets (gfx1250's head)."""
    runtime = ModuleType("sglang.srt.runtime_context")
    runtime.get_parallel = lambda: SimpleNamespace(
        attn_dp_enabled=False, tp_group=SimpleNamespace(world_size=WORLD, rank_in_group=0)
    )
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
    # the ranks' best (value, index) pairs, gathered: rank 0's argmax here
    monkeypatch.setattr(
        dspark_verify_logits, "shard_argmax", lambda shard, **kwargs: shard.float().argmax(dim=-1)
    )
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


def capture_logits(state, proc):
    """The eager run, then the capture, of a target-verify graph's logits: what the capture returns, and the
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
    ],
    ids=["plain", "deferred_gather", "sharded_verify", "aiter_lm_head"],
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
