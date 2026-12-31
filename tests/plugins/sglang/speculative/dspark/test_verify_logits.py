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


class StandInEpilogue:
    """SGLang's ``DsparkVerifyEpilogue`` stand-in with its static greedy accept and folded draft-KV commit."""

    def __init__(self, *, fused=True):
        self.simulate_fold = not fused
        self._fused_accept_tail = True
        self._accept_tail_bs = (1, 0)
        self.folds_commit = True
        self._post_fold = True
        self.stride = ROWS
        self.staged_kv = []
        self.commit_ctx = SimpleNamespace(
            kv_injector=SimpleNamespace(swa_ring_size=None, inject_target_hidden=lambda **kwargs: None)
        )
        self.deferred_draft_kv = SimpleNamespace(
            join_projection=lambda: True, stage=lambda **kwargs: self.staged_kv.append(kwargs)
        )

    def _accept_static_greedy(self, *args, **kwargs):
        return None

    def _serves_accept_tail(self, bs):
        return True

    def _log_accept_tail(self, bs):
        return None

    def greedy_accept(self):
        return self._accept_static_greedy


def epilogue():
    """A DsparkVerifyEpilogue built through the step, its static graphs' accept the fused greedy tail."""
    built = StandInEpilogue()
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


# --- the graph from its last layer's owed post to its accept in one launch -------------------------------------

RUN_STATIC = ROUTES[f"{_VERIFY}.DsparkVerifyEpilogue.run_static"]
STREAMS = 4


@pytest.fixture
def end(sglang, ops, world, monkeypatch):
    """The end of DeepSeek-V4.1-Flash's static verify graph on stand-ins: SGLang's norm, its accept (one request), and
    the ops it is one of: ``whole`` records deepseek_v41_flash_target_tail's calls and writes 3 into its normed rows,
    ``tail`` the verify tail's; ``why`` is what the op falls back with, if anything."""
    from aklr.plugins.sglang.monokernels.deepseek_v41_flash import api as flash

    layernorm = ModuleType("sglang.srt.layers.layernorm")

    class RMSNorm:
        def forward_aiter(self, x):
            return 2 * x

        def forward_native(self, x):
            return 2 * x

        def use_native(self):
            self._forward_method = self.forward_native

    RMSNorm.__module__ = layernorm.__name__
    layernorm.RMSNorm = RMSNorm
    layernorm.is_batch_invariant_mode_enabled = lambda: False
    monkeypatch.setitem(sys.modules, layernorm.__name__, layernorm)
    verify = ModuleType(_VERIFY)
    verify.DsparkVerifyEpilogue = StandInEpilogue
    verify.sampling_argmax = lambda logits: ARGMAX(lambda x: torch.argmax(x, dim=-1), logits)
    monkeypatch.setitem(sys.modules, _VERIFY, verify)
    norm = layernorm.RMSNorm()
    vars(norm).update(
        weight=torch.ones(HIDDEN, dtype=torch.bfloat16),
        has_weight=True,
        variance_epsilon=1e-20,
        variance_size_override=None,
        override_orig_dtype=None,
        cast_x_before_out_mul=False,
        fp32_residual=False,
        x_pad_to_multiple=0,
        _quant_linear=None,
        _forward_method=norm.forward_aiter,
    )
    state = SimpleNamespace(
        sglang=sglang,
        norm=norm,
        whole=[],
        joined=[],
        tail=[],
        issued=[],
        injected=[],
        why=None,
        why_joined=None,
        history=torch.zeros(1, 3),
    )

    class Op:
        def __init__(self, calls, write=lambda call: None):
            self.calls, self.write = calls, write

        def fallback_reason(self, **call):
            if self.calls is state.joined:
                return state.why_joined
            return state.why if self.calls is state.whole else None

        def __call__(self, **call):
            self.calls.append(call)
            self.write(call)

    monkeypatch.setattr(
        flash, "deepseek_v41_flash_target_tail", Op(state.whole, lambda call: call["hidden"].fill_(3))
    )
    monkeypatch.setattr(
        flash, "deepseek_v41_flash_target_end", Op(state.joined, lambda call: call["hidden"].fill_(3))
    )
    monkeypatch.setattr(api, "dspark_verify_tail", Op(state.tail))
    return state


@pytest.fixture
def direct_kv(end, monkeypatch):
    """``end`` with the draft's KV committed in the graph (SGLang's injector, no deferred store), its commit one that
    deepseek_v41_draft_commit takes; ``injected`` records SGLang's commits."""
    end.deferred = False
    end.commit = {"hidden": torch.ones(ROWS, 3 * HIDDEN), "eps": 1e-6, "main_eps": 1e-20, "tp_size": WORLD}
    monkeypatch.setattr(api, "draft_commit_call", lambda injector, **kwargs: end.commit and dict(end.commit))
    return end


def verify_graph(end, built, buf, lm_head, *, fused=True):
    """One run of the graph (``end.sglang.capturing``: its capture): the forward's end, the logits, the accept."""
    rows = torch.full((ROWS, HIDDEN), 2, dtype=torch.bfloat16)
    call = {
        "x": rows,
        "residual": torch.zeros(ROWS, STREAMS, HIDDEN, dtype=torch.bfloat16),
        "post": torch.ones(ROWS, STREAMS),
        "comb": torch.ones(ROWS, STREAMS, STREAMS),
        "pre": torch.ones(ROWS, STREAMS),
    }

    def issue(call):
        end.issued.append(call)
        call["residual_out"].fill_(1)
        call["hidden"].fill_(5)

    held = api.hold_head(call, end.norm, issue)
    hidden = rows if held is None else held[1]
    metadata = SimpleNamespace(forward_mode=target_verify(), next_token_logits_buffer=buf)
    GET_LOGITS(lambda *args: SGLANG_S, end.processor, hidden, lm_head, metadata)
    ints = torch.zeros(1, dtype=torch.int64)
    row_ints = torch.zeros(ROWS, dtype=torch.int64)
    vars(built).update(
        simulate_fold=not fused,
        future_relay=SimpleNamespace(new_seq_lens=ints, output_tokens=ints),
        engram_history=lambda: end.history,
        read_block_accept_lens=lambda bs: ints,
        inject_gate_buf=torch.ones(1, dtype=torch.int32),
        simulated_correct_len=ints,
        **{f"{name}_buf": ints for name in (
            "verify_lens", "correct_len", "bonus", "cap_trim_lens", "commit_lens", "new_seq_lens", "gated_commit_lens"
        )},
        out_tokens_buf=torch.zeros(1, ROWS, dtype=torch.int64),
    )  # fmt: skip
    io = SimpleNamespace(
        candidates=torch.zeros(1, ROWS, dtype=torch.int64),
        logits=buf,
        seq_lens=ints,
        req_pool_indices=ints,
        out_cache_loc=row_ints,
        positions=row_ints,
        hidden=hidden,
    )
    runner = SimpleNamespace(ragged_verify_mode=False, model_runner=SimpleNamespace(is_draft_worker=False))
    out = SimpleNamespace(next_token_logits=buf, hidden_states=rows)
    batch = SimpleNamespace(batch_size=1, forward_mode=target_verify())

    def tail(self, *args):
        if fused:
            RUN_STATIC(
                lambda *args, **kwargs: None, self, io, accept=self.greedy_accept(), gate=self.inject_gate_buf
            )

    CAPTURE_HOOK(tail, built, runner, out, batch, ROWS)
    return held


def end_graph(end, scale=None, **capture):
    """The graph's eager run, then its capture (``scale``: the processor's logit scale by then): what its forward
    held, the epilogue, the logits buffer, the head."""
    built = epilogue()
    if not getattr(end, "deferred", True):
        built.deferred_draft_kv = None
        built.commit_ctx.kv_injector.inject_target_hidden = lambda **kwargs: end.injected.append(kwargs)
    end.processor = processor(end.sglang.logits)
    lm_head = SimpleNamespace(
        weight=torch.randn(VOCAB // WORLD, HIDDEN, generator=torch.Generator().manual_seed(0)).bfloat16(),
        tp_size=WORLD,
        shard_indices=SimpleNamespace(org_vocab_start_index=0),
        quant_method=None,
    )
    buf = torch.full((ROWS, VOCAB), float("nan"))
    end.sglang.capturing = False
    assert verify_graph(end, built, buf, lm_head) is None
    end.sglang.capturing = True
    end.processor.logit_scale = scale
    return verify_graph(end, built, buf, lm_head, **capture), built, buf, lm_head


def logits_of(value, lm_head):
    row = torch.full((ROWS, HIDDEN), value, dtype=torch.bfloat16) @ lm_head.weight.T
    return torch.cat([row] * WORLD, dim=1).float()


def test_a_verify_graph_s_end_is_one_launch_of_its_own_tensors(end):
    held, _, buf, lm_head = end_graph(end)
    # the eager run's warm-up on throwaway outputs, then the capture's
    warm, call = end.whole
    assert call["residual_out"] is held[0] and call["hidden"] is held[1]
    assert call["history"] is end.history and warm["history"] is not end.history
    assert warm["hidden"].data_ptr() != call["hidden"].data_ptr()
    assert call["lm_head_weight"] is lm_head.weight and call["norm_weight"] is end.norm.weight
    assert (call["tp_size"], call["pad"], call["norm_eps"]) == (WORLD, 0, 1e-20)
    # nothing else of the end launched in the capture: the verify tail was the eager run's
    assert not end.issued and len(end.tail) == 1 and buf.isnan().all()


def test_the_draft_s_kv_goes_into_the_one_launch(direct_kv):
    held, built, _, lm_head = end_graph(direct_kv)
    warm, call = direct_kv.joined
    assert not direct_kv.whole and not direct_kv.issued
    # the captures of the draft's layers beside the tail's own normed rows
    assert call["captured"] is direct_kv.commit["hidden"] and call["hidden"] is held[1]
    assert (call["kv_eps"], call["main_eps"], call["norm_eps"]) == (1e-6, 1e-20, 1e-20)
    assert "eps" not in call and call["lm_head_weight"] is lm_head.weight
    # the warm-up commits no row; SGLang's own commit ran at the eager run alone
    assert not warm["gate"].any() and call["gate"] is built.inject_gate_buf and call["gate"].all()
    assert len(direct_kv.injected) == 1


@pytest.mark.parametrize("refusal", ["the op", "the commit"])
def test_where_the_draft_s_kv_cannot_join_the_end_is_one_launch_and_its_commit_sglang_s(direct_kv, refusal):
    if refusal == "the op":
        direct_kv.why_joined = FallbackReason.NOT_QUALIFIED
    else:
        direct_kv.commit = None
    end_graph(direct_kv)
    assert not direct_kv.joined and len(direct_kv.whole) == 2 and len(direct_kv.injected) == 2


def test_a_commit_that_cannot_join_at_the_capture_leaves_the_graph_s_own_launches(direct_kv):
    _, built, buf, lm_head = end_graph(direct_kv)
    direct_kv.joined.clear()
    direct_kv.commit = None
    held = verify_graph(direct_kv, built, buf, lm_head)
    assert not direct_kv.joined and not direct_kv.whole
    assert len(direct_kv.issued) == 1 and (held[1] == 5).all()


def test_a_deferred_kv_store_keeps_its_own_launches(direct_kv):
    direct_kv.deferred = True
    built = end_graph(direct_kv)[1]
    assert not direct_kv.joined and len(direct_kv.whole) == 2 and len(built.staged_kv) == 2


def test_a_step_that_reads_the_logits_after_the_one_launch_computes_them_from_its_normed_rows(end):
    _, built, buf, lm_head = end_graph(end)
    result = SimpleNamespace(can_run_cuda_graph=True, logits_output=SimpleNamespace(next_token_logits=buf))
    batch = SimpleNamespace(return_logprob=True, sampling_info=None)
    assert api.settle(SimpleNamespace(verify_epilogue=built), batch, result, (1, True))
    assert torch.equal(buf, logits_of(3, lm_head))


def test_a_graph_whose_accept_is_another_runs_the_held_launches_before_its_logits(end):
    held, _, buf, lm_head = end_graph(end, fused=False)
    assert len(end.issued) == 1 and len(end.whole) == 1
    assert (held[0] == 1).all() and torch.equal(buf, logits_of(5, lm_head))


def test_logits_that_sglang_computes_find_the_held_rows_written(end):
    held, *_ = end_graph(end, scale=0.5, fused=False)
    assert len(end.issued) == 1 and (held[1] == 5).all()


def test_rows_the_one_launch_does_not_serve_keep_the_graph_s_own_launches(end):
    end.why = FallbackReason.NOT_QUALIFIED
    held, _, buf, _ = end_graph(end)
    assert held is None and not end.whole and not end.issued
    assert len(end.tail) == 2 and buf.isnan().all()


@pytest.mark.parametrize(
    "attrs",
    [
        {"variance_size_override": 4},
        {"cast_x_before_out_mul": True},
        {"x_pad_to_multiple": 64},
        {"weight": torch.ones(HIDDEN)},
        {"native": True},
    ],
    ids=lambda attrs: next(iter(attrs)),
)
def test_a_norm_that_is_not_aiter_s_plain_one_is_computed_by_the_forward(end, attrs):
    vars(end.norm).update(attrs)
    if "native" in attrs:
        end.norm.use_native()
    assert end_graph(end)[0] is None and not end.whole
