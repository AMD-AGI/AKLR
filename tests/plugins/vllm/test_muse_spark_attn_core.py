# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's attention on vLLM to AKLR's muse_spark_attn_core: which steps the route takes, what it hands the
op, and what vLLM runs where the op declines."""

import inspect
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.core.contract.semantics import row_major_inputs
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.muse_spark.attn_core import api
from tests.op_case import OpCase

CALLEE = "vllm.models.muse_spark.amd.model.MuseSparkAttention.forward"
(ATTENTION,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)
OP_PARAMETERS = inspect.signature(api.muse_spark_attn_core)

HEADS, KV_HEADS, DIM, BLOCK = 2, 1, 64, 16
Q_SIZE, KV_SIZE = HEADS * DIM, KV_HEADS * DIM
ROWS, REQUESTS = 4, 2


class Attention(SimpleNamespace):
    """vLLM's MuseSparkAttention as the route reads it; ``calls``: vLLM's functions it ran, in order."""

    def qkv_proj(self, hidden_states):
        self.calls.append("qkv_proj")
        return self.qkv, None

    def _qk_norm_rope_kv_insert(self, qkv, positions):
        self.calls.append("insert")
        assert qkv is self.qkv
        return qkv.split([Q_SIZE, KV_SIZE, KV_SIZE, Q_SIZE], dim=-1)

    def back(self, attn_output, gate):
        self.calls.append("back")
        return attn_output, gate


def attention_of(**changed):
    """A layer vLLM inserts into with its fused op, with RoPE, on a bf16 cache."""
    impl = SimpleNamespace(
        scale=0.5, sliding_window=(2047, 0), sinks=None, alibi_slopes=None, logits_soft_cap=0.0
    )
    layer = SimpleNamespace(
        layer_name="layers.3.attn", impl=impl, kv_cache_dtype="auto", kv_sharing_target_layer_name=None
    )
    fields = dict(
        calls=[],
        qkv=torch.arange(ROWS * (2 * Q_SIZE + 2 * KV_SIZE), dtype=torch.float32).reshape(ROWS, -1).bfloat16(),
        attn=layer,
        fused_qk_norm_rope_kv_insert=True,
        use_o_gate=True,
        use_rope=True,
        rotary_emb=SimpleNamespace(cos_sin_cache=torch.zeros(8, DIM), rotary_dim=DIM),
        head_dim=DIM,
        q_size=Q_SIZE,
        kv_size=KV_SIZE,
        rms_norm_eps=1e-5,
    )
    return Attention(**{**fields, **changed})


def metadata_of(**changed):
    """A step of two requests, two new tokens each, and nothing else."""
    fields = dict(
        num_actual_tokens=ROWS,
        num_decode_tokens=ROWS,
        num_decodes=REQUESTS,
        num_prefills=0,
        num_extends=0,
        causal=True,
        decode_metadata=SimpleNamespace(max_query_len=2),
        query_start_loc=torch.tensor([0, 2, 4, 4], dtype=torch.int32),
        seq_lens=torch.tensor([20, 9, 0], dtype=torch.int32),
        block_table=torch.zeros(3, 2, dtype=torch.int32),
    )
    return SimpleNamespace(**{**fields, **changed})


@pytest.fixture
def vllm(monkeypatch):
    """vLLM as decode_step reads it: the forward context (``state.mode``, ``state.metadata``, the layer's cache and
    slots), the breakable capture (``state.capturing``), whether a KV connector is configured
    (``state.kv_connector``), the config vLLM has set (``state.config``) and whether the stream is being
    captured (``state.stream_capturing``)."""
    state = SimpleNamespace(
        mode="none",
        capturing=None,
        kv_connector=False,
        config=SimpleNamespace(speculative_config=SimpleNamespace(enable_adaptive_verification=False)),
        stream_capturing=False,
        metadata=metadata_of(),
        kv_cache=torch.zeros(8, KV_HEADS, BLOCK, 2 * DIM, dtype=torch.bfloat16),
        slot_mapping=torch.arange(ROWS, dtype=torch.int64),
        has_context=True,
    )
    modules = {
        name: ModuleType(name)
        for name in (
            "vllm",
            "vllm.compilation",
            "vllm.compilation.breakable_cudagraph",
            "vllm.config",
            "vllm.distributed",
            "vllm.distributed.kv_transfer",
            "vllm.forward_context",
            "vllm.model_executor",
            "vllm.model_executor.layers",
            "vllm.model_executor.layers.attention",
            "vllm.model_executor.layers.attention.attention",
        )
    }
    capture = SimpleNamespace(
        current=lambda: None if state.capturing is None else SimpleNamespace(_capturing=state.capturing)
    )
    modules["vllm.compilation.breakable_cudagraph"].BreakableCUDAGraphCapture = capture
    modules["vllm.config"].CUDAGraphMode = SimpleNamespace(FULL="full", PIECEWISE="piecewise", NONE="none")
    modules["vllm.config"].get_current_vllm_config_or_none = lambda: state.config
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state.stream_capturing)
    modules["vllm.distributed.kv_transfer"].has_kv_transfer_group = lambda: state.kv_connector
    context = modules["vllm.forward_context"]
    context.is_forward_context_available = lambda: state.has_context
    context.get_forward_context = lambda: SimpleNamespace(cudagraph_runtime_mode=state.mode)
    modules["vllm.model_executor.layers.attention.attention"].get_attention_context = lambda layer_name: (
        state.metadata,
        None,
        state.kv_cache,
        state.slot_mapping,
    )
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return state


class Op:
    """The op as the route sees it: ``reason`` when it declines, else its output."""

    def __init__(self, reason=None):
        self.reason, self.calls = reason, []
        self.out = torch.ones(ROWS, HEADS, DIM, dtype=torch.bfloat16)

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.reason if self.reason is not None else self.out


def test_a_uniform_decode_step_is_the_ops(vllm):
    attention = attention_of()
    step = api.decode_step(attention, torch.zeros(ROWS, 8))
    assert step.kv_cache is vllm.kv_cache and step.slot_mapping is vllm.slot_mapping
    # the step's requests, not the buffers' padding
    assert step.cu_seqlens_q.tolist() == [0, 2, 4] and step.seqused_k.tolist() == [20, 9]
    assert step.block_table.shape == (REQUESTS, 2)
    assert step.cos_sin is attention.rotary_emb.cos_sin_cache and step.rope is True
    assert (step.softmax_scale, step.max_seqlen_q, step.window_size, step.eps) == (0.5, 2, (2047, 0), 1e-5)


def test_a_layer_without_rope_gets_a_table_nothing_reads(vllm):
    step = api.decode_step(attention_of(use_rope=False, rotary_emb=None), torch.zeros(ROWS, 8))
    assert step.rope is False and step.cos_sin.shape == (1, DIM) and step.cos_sin.dtype == torch.float32


def test_layers_without_rope_of_two_head_sizes_each_get_a_table_of_their_own(vllm):
    """A second model on the device (a drafter) with another head size: a table of the first's width is not a
    rotary table of this layer's, and the op would decline every call of it."""
    wide = api.decode_step(
        attention_of(use_rope=False, rotary_emb=None, head_dim=2 * DIM), torch.zeros(ROWS, 8)
    )
    narrow = api.decode_step(attention_of(use_rope=False, rotary_emb=None), torch.zeros(ROWS, 8))
    again = api.decode_step(attention_of(use_rope=False, rotary_emb=None), torch.zeros(ROWS, 8))
    assert wide.cos_sin.shape == (1, 2 * DIM) and narrow.cos_sin.shape == (1, DIM)
    assert again.cos_sin is narrow.cos_sin


@pytest.mark.parametrize(
    "changed",
    [
        {"num_prefills": 1},
        {"num_extends": 1},
        {"num_actual_tokens": ROWS - 1},
        {"num_decode_tokens": ROWS - 1},
        {"num_decodes": 3},
        {"decode_metadata": SimpleNamespace(max_query_len=1)},
        {"decode_metadata": None},
        {"causal": False},
    ],
    ids=[
        "a_prefill",
        "an_extend",
        "padded_rows",
        "other_rows",
        "ragged_requests",
        "single_token_decode",
        "no_decode",
        "not_causal",
    ],
)
def test_any_other_step_stays_with_vllm(vllm, changed):
    vllm.metadata = metadata_of(**changed)
    assert api.decode_step(attention_of(), torch.zeros(ROWS, 8)) is None


@pytest.mark.parametrize(
    "changed",
    [{"fused_qk_norm_rope_kv_insert": False}, {"use_o_gate": False}],
    ids=["no_fused_insert", "no_output_gate"],
)
def test_a_layer_vllm_runs_otherwise_stays_with_vllm(vllm, changed):
    assert api.decode_step(attention_of(**changed), torch.zeros(ROWS, 8)) is None


def _sinks(attention, vllm):
    attention.attn.impl.sinks = torch.zeros(HEADS)


def _alibi(attention, vllm):
    attention.attn.impl.alibi_slopes = torch.zeros(HEADS)


def _softcap(attention, vllm):
    attention.attn.impl.logits_soft_cap = 30.0


def _fp8_cache(attention, vllm):
    attention.attn.kv_cache_dtype = "fp8"


def _cache_of_another_dtype(attention, vllm):
    vllm.kv_cache = vllm.kv_cache.to(torch.float16)


def _shared_cache(attention, vllm):
    attention.attn.kv_sharing_target_layer_name = "layers.1.attn"


def _slots_of_other_rows(attention, vllm):
    vllm.slot_mapping = torch.arange(ROWS + 1, dtype=torch.int64)


def _bf16_rotary_table(attention, vllm):
    attention.rotary_emb.cos_sin_cache = attention.rotary_emb.cos_sin_cache.bfloat16()


def _partial_rotary_table(attention, vllm):
    attention.rotary_emb.rotary_dim = DIM // 2


@pytest.mark.parametrize(
    "change",
    [
        _sinks,
        _alibi,
        _softcap,
        _fp8_cache,
        _cache_of_another_dtype,
        _shared_cache,
        _slots_of_other_rows,
        _bf16_rotary_table,
        _partial_rotary_table,
    ],
    ids=lambda change: change.__name__.lstrip("_"),
)
def test_a_layer_the_op_does_not_state_stays_with_vllm(vllm, change):
    """Each of these the op would compute wrong: it has no sinks, ALiBi or softcap, reads and writes a bf16 cache
    of the layer's own, one slot a row, and rotates the whole head with an fp32 table."""
    attention = attention_of()
    assert api.decode_step(attention, torch.zeros(ROWS, 8)) is not None
    change(attention, vllm)
    assert api.decode_step(attention, torch.zeros(ROWS, 8)) is None


def test_a_worker_with_a_kv_connector_stays_with_vllm(vllm):
    """vLLM waits for a layer's KV and saves it around its attention call; the op runs neither hook."""
    vllm.kv_connector = True
    assert api.decode_step(attention_of(), torch.zeros(ROWS, 8)) is None


@pytest.mark.parametrize(
    ("capturing", "mode", "is_taken"),
    [
        (True, "piecewise", False),
        (True, "none", False),
        (True, "full", True),
        (False, "piecewise", True),
        (None, "none", True),
    ],
    ids=["piecewise_capture", "capture_of_no_mode", "full_capture", "capture_paused", "eager"],
)
def test_a_capture_that_breaks_at_the_attention_stays_with_vllm(vllm, capturing, mode, is_taken):
    """vLLM runs the attention of a piecewise graph outside the graph, on each step's batch."""
    vllm.capturing, vllm.mode = capturing, mode
    assert (api.decode_step(attention_of(), torch.zeros(ROWS, 8)) is not None) is is_taken


def test_a_capture_with_adaptive_verification_stays_with_vllm(vllm):
    """A full graph of adaptive verification replays any mix of new tokens a request; its eager steps are each
    their own batch."""
    attention = attention_of()
    vllm.config.speculative_config.enable_adaptive_verification = True
    assert api.decode_step(attention, torch.zeros(ROWS, 8)) is not None
    vllm.config, vllm.stream_capturing, vllm.capturing, vllm.mode = None, True, True, "full"
    assert api.decode_step(attention, torch.zeros(ROWS, 8)) is None


def test_a_capture_before_vllm_sets_its_config_stays_with_vllm(vllm):
    """Whether adaptive verification is on is read under vLLM's config; until then a capture is taken to have it."""
    attention = attention_of()
    config, vllm.config = vllm.config, None
    vllm.stream_capturing, vllm.capturing, vllm.mode = True, True, "full"
    assert api.decode_step(attention, torch.zeros(ROWS, 8)) is None
    vllm.config = config
    assert api.decode_step(attention, torch.zeros(ROWS, 8)) is not None
    vllm.config = None
    assert api.decode_step(attention, torch.zeros(ROWS, 8)) is not None


def test_a_step_without_a_cache_or_a_context_stays_with_vllm(vllm):
    vllm.kv_cache = torch.tensor([], dtype=torch.bfloat16)
    assert api.decode_step(attention_of(), torch.zeros(ROWS, 8)) is None
    vllm.has_context = False
    assert api.decode_step(attention_of(), torch.zeros(ROWS, 8)) is None


def test_the_route_takes_vllms_parameters():
    assert list(inspect.signature(ATTENTION).parameters) == ["self", "positions", "hidden_states", "shard"]


def test_a_step_that_is_not_the_ops_makes_no_call(monkeypatch):
    op, attention = Op(), attention_of()
    monkeypatch.setattr(api, "muse_spark_attn_core", op)
    monkeypatch.setattr(api, "decode_step", lambda attention, hidden_states: None)
    assert ATTENTION(attention, torch.arange(ROWS), torch.zeros(ROWS, 8)) is FallbackReason.OUT_OF_CONTRACT
    assert op.calls == [] and attention.calls == []


def test_a_token_sharded_step_goes_back_to_vllm_untouched(monkeypatch):
    """vLLM 0.35.0 hands the attention a shard of the step's rows (``shard``) where it keeps the stream by token:
    its forward gathers the rows before the projection and reduce-scatters the output, which the op does not
    state. Such a step is vLLM's whatever its rows are: neither the step nor the op is asked."""
    op, attention, asked = Op(), attention_of(), []
    monkeypatch.setattr(api, "muse_spark_attn_core", op)
    monkeypatch.setattr(api, "decode_step", lambda attention, hidden_states: asked.append(attention))
    shard = SimpleNamespace(num_tokens=ROWS)
    reason = ATTENTION(attention, torch.arange(ROWS), torch.zeros(ROWS, 8), shard)
    assert reason is FallbackReason.OUT_OF_CONTRACT
    assert asked == [] and op.calls == [] and attention.calls == []


def step_of(attention):
    return api.DecodeStep(
        kv_cache=object(),
        cu_seqlens_q=object(),
        seqused_k=object(),
        block_table=object(),
        slot_mapping=object(),
        cos_sin=object(),
        softmax_scale=0.5,
        max_seqlen_q=2,
        window_size=(2047, 0),
        rope=True,
        eps=1e-5,
    )


def test_the_op_takes_the_projection_and_the_steps_operands(monkeypatch):
    """The projection goes to the op raw, with the layer's cache and the step's metadata; its output and the
    projection's gate columns go on to vLLM's output gate."""
    op, attention = Op(), attention_of()
    step = step_of(attention)
    positions = torch.arange(ROWS)
    monkeypatch.setattr(api, "muse_spark_attn_core", op)
    monkeypatch.setattr(api, "decode_step", lambda attention, hidden_states: step)
    attn_output, gate = ATTENTION(attention, positions, torch.zeros(ROWS, 8))
    assert attention.calls == ["qkv_proj", "back"]
    ((args, kwargs),) = op.calls
    assert args[0] is attention.qkv and args[1] is step.kv_cache
    assert args[2:6] == (step.cu_seqlens_q, step.seqused_k, step.block_table, step.slot_mapping)
    assert args[6] is positions and args[7] is step.cos_sin and args[8:] == (0.5, 2)
    assert kwargs == {"window_size": (2047, 0), "rope": True, "eps": 1e-5, "out_dtype": torch.bfloat16}
    assert attn_output.shape == (ROWS, Q_SIZE) and attn_output.data_ptr() == op.out.data_ptr()
    assert torch.equal(gate, attention.qkv[:, Q_SIZE + 2 * KV_SIZE :])


@pytest.mark.parametrize("use_rope", [True, False], ids=["rope", "no_rope"])
def test_a_steps_call_is_a_point_of_the_contract(vllm, monkeypatch, use_rope):
    """What the route hands the op for a step of vLLM's is a call the contract states: the dispatch keys it."""
    op, attention = Op(), attention_of(use_rope=use_rope)
    monkeypatch.setattr(api, "muse_spark_attn_core", op)
    ATTENTION(attention, torch.arange(ROWS), torch.zeros(ROWS, 8))
    ((args, kwargs),) = op.calls
    bound = OP_PARAMETERS.bind(*args, **kwargs)  # the api's parameters
    bound.apply_defaults()
    codec = FastKeyCodec.from_contract(api.MUSE_SPARK_ATTN_CORE)
    key = FastKeyFnGenerator(codec, None).generate()(dict(bound.arguments))
    assert key is not None
    point = codec.to_point(key)
    assert point.axes == {
        "total_q": ROWS,
        "batch": REQUESTS,
        "n_offsets": REQUESTS + 1,
        "qkv_width": 2 * Q_SIZE + 2 * KV_SIZE,
        "n_kv_heads": KV_HEADS,
        "kv_dim": 2 * DIM,
        "n_blocks": 8,
        "block_size": BLOCK,
        "max_blocks": 2,
        "n_positions": 8 if use_rope else 1,
    }
    assert point.attrs == {"max_seqlen_q": 2, "window_size": (2047, 0), "rope": use_rope}


@pytest.mark.parametrize(
    "reason", [FallbackReason.NOT_MEASURED, FallbackReason.NOT_WARMED], ids=["not_measured", "not_warmed"]
)
def test_a_declined_op_runs_vllms_two_calls_on_the_projection_made(monkeypatch, reason):
    op, attention = Op(reason), attention_of()
    attended = torch.zeros(ROWS, Q_SIZE, dtype=torch.bfloat16)

    def attn(q, key, value):
        attention.calls.append("attn")
        assert key is None and value is None and torch.equal(q, attention.qkv[:, :Q_SIZE])
        return attended

    attention.attn = attn
    monkeypatch.setattr(api, "muse_spark_attn_core", op)
    monkeypatch.setattr(api, "decode_step", lambda attention, hidden_states: step_of(attention))
    attn_output, gate = ATTENTION(attention, torch.arange(ROWS), torch.zeros(ROWS, 8))
    assert attention.calls == ["qkv_proj", "insert", "attn", "back"]
    assert attn_output is attended and torch.equal(gate, attention.qkv[:, Q_SIZE + 2 * KV_SIZE :])


def attending(attention, attended):
    """``attention`` with vLLM's attention call recorded: ``attn`` and the key and value it was handed."""

    class Layer(SimpleNamespace):
        def __call__(self, q, key, value):
            attention.calls.append(("attn", key, value))
            assert torch.equal(q, attention.qkv[:, :Q_SIZE])
            return attended

    attention.attn = Layer(**vars(attention.attn))
    return attention


def test_attend_hands_a_step_of_the_ops_to_the_op(vllm, monkeypatch):
    """The helper for a route that runs the layer's attention itself: the op's output and the gate's columns,
    and none of vLLM's two calls."""
    op, attention = Op(), attending(attention_of(), None)
    positions = torch.arange(ROWS)
    monkeypatch.setattr(api, "muse_spark_attn_core", op)
    attn_output, gate = api.attend(attention, positions, attention.qkv)
    assert attention.calls == []
    ((args, kwargs),) = op.calls
    assert args[0] is attention.qkv and args[1] is vllm.kv_cache and args[5] is vllm.slot_mapping
    assert args[6] is positions and kwargs["out_dtype"] == torch.bfloat16
    assert attn_output.shape == (ROWS, Q_SIZE) and attn_output.data_ptr() == op.out.data_ptr()
    assert torch.equal(gate, attention.qkv[:, Q_SIZE + 2 * KV_SIZE :])


def test_attend_runs_vllms_two_calls_where_the_op_declines(vllm, monkeypatch):
    op = Op(FallbackReason.NO_WORKLOAD)
    attended = torch.zeros(ROWS, Q_SIZE, dtype=torch.bfloat16)
    attention = attending(attention_of(), attended)
    monkeypatch.setattr(api, "muse_spark_attn_core", op)
    attn_output, gate = api.attend(attention, torch.arange(ROWS), attention.qkv)
    assert len(op.calls) == 1 and attention.calls == ["insert", ("attn", None, None)]
    assert attn_output is attended and torch.equal(gate, attention.qkv[:, Q_SIZE + 2 * KV_SIZE :])


def test_attend_runs_vllms_two_calls_on_a_step_that_is_not_the_ops(vllm, monkeypatch):
    """A step with a prefill in it: the op is not asked."""
    op = Op()
    attended = torch.zeros(ROWS, Q_SIZE, dtype=torch.bfloat16)
    attention = attending(attention_of(), attended)
    vllm.metadata = metadata_of(num_prefills=1)
    monkeypatch.setattr(api, "muse_spark_attn_core", op)
    attn_output, _ = api.attend(attention, torch.arange(ROWS), attention.qkv)
    assert op.calls == [] and attention.calls == ["insert", ("attn", None, None)] and attn_output is attended


def test_attend_hands_a_layer_without_the_fused_insert_its_keys_and_values(vllm, monkeypatch):
    """vLLM's attention then writes the cache itself: it takes q, k and v in order, and the op is not asked."""
    op = Op()
    attended = torch.zeros(ROWS, Q_SIZE, dtype=torch.bfloat16)
    attention = attending(attention_of(fused_qk_norm_rope_kv_insert=False), attended)
    monkeypatch.setattr(api, "muse_spark_attn_core", op)
    attn_output, gate = api.attend(attention, torch.arange(ROWS), attention.qkv)
    assert op.calls == [] and attn_output is attended
    insert, (name, key, value) = attention.calls
    assert (insert, name) == ("insert", "attn")
    assert torch.equal(key, attention.qkv[:, Q_SIZE : Q_SIZE + KV_SIZE])
    assert torch.equal(value, attention.qkv[:, Q_SIZE + KV_SIZE : Q_SIZE + 2 * KV_SIZE])
    assert torch.equal(gate, attention.qkv[:, Q_SIZE + 2 * KV_SIZE :])


@pytest.mark.parametrize(
    ("mode", "adaptive"),
    [("piecewise", False), ("full", True)],
    ids=["piecewise_capture", "adaptive_capture"],
)
def test_attend_leaves_the_captures_the_route_leaves_to_vllm(vllm, monkeypatch, mode, adaptive):
    """Reached through another route's layer the op declines the same captures: a piecewise one, where vLLM
    runs the attention outside the graph, and any capture with adaptive verification on."""
    op = Op()
    attended = torch.zeros(ROWS, Q_SIZE, dtype=torch.bfloat16)
    attention = attending(attention_of(), attended)
    vllm.config.speculative_config.enable_adaptive_verification = adaptive
    monkeypatch.setattr(api, "muse_spark_attn_core", op)
    api.attend(attention, torch.arange(ROWS), attention.qkv)  # eager: the op's
    assert len(op.calls) == 1 and attention.calls == []
    vllm.stream_capturing, vllm.capturing, vllm.mode = True, True, mode
    attn_output, _ = api.attend(attention, torch.arange(ROWS), attention.qkv)
    assert (
        len(op.calls) == 1 and attention.calls == ["insert", ("attn", None, None)] and attn_output is attended
    )


def test_attend_hands_a_full_capture_to_the_op(vllm, monkeypatch):
    """A full graph without adaptive verification replays the captured batch's shape: the op is captured."""
    op, attention = Op(), attending(attention_of(), None)
    monkeypatch.setattr(api, "muse_spark_attn_core", op)
    vllm.stream_capturing, vllm.capturing, vllm.mode = True, True, "full"
    api.attend(attention, torch.arange(ROWS), attention.qkv)
    assert len(op.calls) == 1 and attention.calls == []


class SmallWorkload:
    """The contract's small Point as validation runs it: its draws, and the reference on one."""

    def __init__(self):
        case = OpCase.of("muse_spark_attn_core@1.0")
        self.contract, self.schema = case.contract, case.schema()
        self.attrs = case.point.attrs
        self.schema_json = self.schema.model_dump(mode="json")
        self.distributions = self.schema.distributions_at(case.point)

    def draw(self, trial):
        workload = self.schema_json["workloads"][0]
        return row_major_inputs(
            self.schema_json, workload, self.distributions, input_set=f"trial {trial}", device="cpu"
        )

    def reference(self, drawn):
        return self.contract.reference.reference(**drawn, **self.attrs)["out"]

    def check(self, outputs, expected):
        return self.contract.reference.check(outputs, expected, self.schema)


def small_workload():
    return SmallWorkload()


def homes(drawn):
    """The slot each row's request names at the row's position."""
    block_size = drawn["kv_cache"].shape[2]
    offsets = drawn["cu_seqlens_q"].long()
    lengths = offsets.diff()
    request = torch.arange(lengths.numel()).repeat_interleave(lengths)
    position = (drawn["seqused_k"].long() - lengths - offsets[:-1])[request] + torch.arange(request.numel())
    return drawn["block_table"].long()[request, position // block_size] * block_size + position % block_size


def test_the_draws_write_the_slots_the_block_tables_name():
    """What every served call does and validation must run: a new token's slot is the one its request's block
    table names at its position, so the attention reads the key and value the call has just written. Some rows
    are padded (a negative slot) and some written elsewhere."""
    workload = small_workload()
    tied = padded = displaced = 0
    for trial in range(24):
        drawn = workload.draw(trial)
        home, slot = homes(drawn), drawn["slot_mapping"]
        tied += int((slot == home).sum())
        padded += int((slot < 0).sum())
        displaced += int(((slot >= 0) & (slot != home)).sum())
        # the contract's precondition: no table names a written slot at another position
        assert drawn["block_table"].unique().numel() == drawn["block_table"].numel()
    assert tied > 48 and padded > 0 and displaced > 0


@pytest.mark.parametrize("is_tied", [True, False], ids=["written_where_the_table_names", "written_elsewhere"])
def test_the_reference_reads_a_new_token_where_the_table_names_its_slot(is_tied):
    """The first request's first new token's value reaches the request's two rows exactly when its slot is the
    one the block table names at its position; never another request's rows."""
    workload = small_workload()
    draws = (workload.draw(trial) for trial in range(64))
    drawn = next(d for d in draws if bool(d["slot_mapping"][0] == homes(d)[0]) is is_tied)
    drawn = dict(drawn, softmax_scale=1e-3)  # every visible token weighs about the same
    before = workload.reference(drawn)
    changed = dict(drawn, qkv=drawn["qkv"].clone())
    changed["qkv"][0, Q_SIZE + KV_SIZE : Q_SIZE + 2 * KV_SIZE] += 64.0  # the token's value head
    after = workload.reference(changed)
    differs = (before != after).flatten(1).any(1)
    assert differs.tolist() == [is_tied, is_tied, False, False]


def test_a_scale_at_float32s_largest_value_leaves_the_reference_finite():
    """softmax_scale's whole interval is the op's: queries of zeros give every key the same weight."""
    workload = small_workload()
    drawn = workload.draw(0)
    drawn = dict(drawn, qkv=drawn["qkv"].clone(), softmax_scale=3.4028234e38)
    drawn["qkv"][:, : 2 * 64] = 0
    out = workload.reference(drawn)
    assert bool(out.isfinite().all())


def halved_head(expected):
    out = expected.clone()
    out[517, 3] *= 0.5
    return out


def part_of_a_head_zeroed(expected):
    out = expected.clone()
    out[517, 3, :21] = 0
    return out


@pytest.mark.parametrize("wrong", [halved_head, part_of_a_head_zeroed], ids=lambda wrong: wrong.__name__)
def test_one_wrong_head_of_a_large_batch_fails_its_row(wrong):
    """A batch of 128 requests: an error confined to one head of one token is within the bound on the whole
    output, and outside the bound on its row."""
    workload = small_workload()
    generator = torch.Generator().manual_seed(0)
    expected = {
        "out": torch.randn(1024, 16, 64, generator=generator).bfloat16(),
        "kv_cache": torch.zeros(2, 1, 16, 128, dtype=torch.bfloat16),
    }
    assert workload.check(dict(expected), expected) == {}
    outputs = dict(expected, out=wrong(expected["out"]))
    is_within, _ = (
        workload.schema.tensors()["out"].error_bounds[0][1].compare(outputs["out"], expected["out"])
    )
    assert is_within
    failures = workload.check(outputs, expected)
    assert (
        failures.keys() == {"out"}
        and "1 of 1024 query rows" in failures["out"]
        and "row 517" in failures["out"]
    )


def test_rounding_noise_on_every_row_passes_the_row_bound():
    workload = small_workload()
    generator = torch.Generator().manual_seed(0)
    out = torch.randn(64, 16, 64, generator=generator)
    expected = {"out": out.bfloat16(), "kv_cache": torch.zeros(2, 1, 16, 128, dtype=torch.bfloat16)}
    noisy = (out * (1 + 2.0**-8 * torch.rand(out.shape, generator=generator))).bfloat16()
    assert workload.check(dict(expected, out=noisy), expected) == {}


def test_a_row_that_is_not_finite_is_the_whole_bounds_to_judge():
    """The row bound reads the elements finite on both sides; a NaN the reference does not have fails the
    contract's bound."""
    workload = small_workload()
    expected = {
        "out": torch.ones(4, 2, 64).bfloat16(),
        "kv_cache": torch.zeros(2, 1, 16, 128, dtype=torch.bfloat16),
    }
    out = expected["out"].clone()
    out[1, 0, 0] = torch.nan
    failures = workload.check(dict(expected, out=out), expected)
    assert "non-finite mismatches" in failures["out"] and "query rows" not in failures["out"]
