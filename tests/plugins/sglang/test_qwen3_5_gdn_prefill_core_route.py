# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Qwen3.5 GDN route at a Qwen3.8 prefill (sigmoid output gate, Quark per-token FP8 projections),
on stand-ins: the input projections share one per-token quantization; the core op takes the live
batch's slots, boundaries and prefix flags, writing the layer's core rows, in an eager break when a
breakable prefill CUDA graph records the layer; the gated-norm op reads the Z columns in place and
hands out_proj's GEMM its per-token FP8 values and scales. Prefix-cache tracking writes the tracked
convolution rows before the op and sglang's snapshot copies after it. A batch the core op does not
take runs sglang's own core inside the break; outside a graph it, and a layer the two ops do not
cover, goes to the single sigmoid-gate prefill op, whose own route decides between it and sglang."""

import enum
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.qwen3_5 import api

TARGET = "sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward"
(GDN_FORWARD,) = (declared.route for declared in hook.routes() if declared.target == TARGET)

ROWS, HEADS, KEY_HEADS, DIM = 8, 6, 2, 128
CONV = 2 * KEY_HEADS * DIM + HEADS * DIM
WIDTH = HEADS * DIM


class ForwardMode(enum.Enum):
    DECODE = 1
    EXTEND = 2
    TARGET_VERIFY = 3


class QuarkW8A8Fp8:
    per_token, weight_qscheme, cutlass_fp8_supported = True, "per_channel", False


class Op:
    """An op's api: takes every call unless told otherwise, records what it was handed."""

    def __init__(self, result, ask=None, answer=None):
        self.result, self.ask, self.answer, self.asked, self.calls = result, ask, answer, [], []

    def fallback_reason(self, **kwargs):
        self.asked.append(kwargs)
        return self.ask

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.result if self.answer is None else self.answer


class Linear:
    def __init__(self, out_features):
        self.scheme = self.quant_method = QuarkW8A8Fp8()
        self.weight = torch.empty(2560, out_features)
        self.weight_scale = torch.ones(out_features, 1)
        self.input_scale = self.bias = None


class Layer:
    def __init__(self, gate="sigmoid"):
        self.in_proj_qkvz, self.in_proj_ba, self.out_proj = (
            Linear(CONV + WIDTH),
            Linear(2 * HEADS),
            Linear(2560),
        )
        self.attn = SimpleNamespace(
            activation="silu",
            bias=None,
            layer_id=3,
            head_k_dim=DIM,
            num_v_heads=HEADS,
            conv_weights=torch.zeros(CONV, 4),
        )
        self.norm = SimpleNamespace(
            activation=gate, eps=1e-6, weight=torch.zeros(DIM), norm_before_gate=True, group_size=None
        )
        self.head_v_dim = DIM
        self.A_log, self.dt_bias = torch.zeros(HEADS), torch.zeros(HEADS)
        self._fused_in_proj_weight = None
        self.input_proj_calls = 0

    def _forward_input_proj(self, hidden_states):
        self.input_proj_calls += 1
        return torch.zeros(hidden_states.shape[0], CONV + WIDTH), torch.zeros(
            hidden_states.shape[0], 2 * HEADS
        )

    def fix_query_key_value_ordering(self, qkvz, ba):
        q, k, v, z = qkvz.split([KEY_HEADS * DIM, KEY_HEADS * DIM, WIDTH, WIDTH], dim=-1)
        b, a = ba.split([HEADS, HEADS], dim=-1)
        return q, k, v.reshape(v.shape[0], HEADS, DIM), z.reshape(z.shape[0], HEADS, DIM), b, a


class Backend(SimpleNamespace):
    """sglang's linear attention backend, recording the prefill states it is told to track."""

    def _track_mamba_state_extend(self, batch, h, ssm_states, metadata, h_track_buf=None):
        self.tracked.append((h, ssm_states, metadata, h_track_buf))


def metadata(sequences=2, rows=ROWS):
    return SimpleNamespace(
        mamba_cache_indices=torch.tensor([5, 2, 7][:sequences], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 3, rows][: sequences + 1], dtype=torch.int32),
        has_mamba_track_mask=False,
        track_ssm_h_src=torch.zeros(0, dtype=torch.int64),
        track_ssm_h_batch_src=None,
        track_chunk_idx=None,
        track_ssm_recompute_dst=None,
    )


@pytest.fixture
def sglang(monkeypatch):
    """sglang 1.0.0's modules the route imports, as stand-ins; returns its linear attention backend."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    cache = SimpleNamespace(
        conv=[torch.zeros(9, CONV, 3)], temporal=torch.zeros(9, HEADS, DIM, DIM, dtype=torch.bfloat16)
    )
    backend = Backend(
        forward_metadata=metadata(),
        state_layer_cache=lambda layer_id: cache,
        mis_metadata=None,
        # set while a breakable prefill graph runs sglang's linear extend inside the graph
        prefill_graph_metadata=None,
        gemms=[],
        quantized=[],
        tracked=[],
        sglang_cores=[],
        breaks=[],
        bcg=False,
        batch=SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=2,
            extend_seq_lens_cpu=[3, ROWS - 3],
            extend_prefix_lens=torch.tensor([0, 64]),
            global_num_token_non_padded_cpu=ROWS,
        ),
    )

    def apply_fp8_linear(values, weight, weight_scale, input_scale=None, **kwargs):
        backend.gemms.append((values, input_scale, weight))
        return torch.zeros(values.shape[0], weight.shape[1])

    def per_token_group_quant_fp8(x, group_size):
        backend.quantized.append((x, group_size))
        return torch.zeros(x.shape, dtype=torch.float8_e4m3fn), torch.ones(x.shape[0], 1)

    def eager_on_graph(fn=None, on_capture=None, **kwargs):
        # sglang 1.0.0 records the call while capturing without running it; on_capture is host setup
        def wrap(inner):
            def run(*args):
                backend.breaks.append((inner, on_capture, kwargs, args))
                out = inner(*args)
                assert out is None, "a graph break returns None"

            return run

        return wrap(fn) if fn is not None else wrap

    def published():
        if not backend.bcg:
            raise RuntimeError("No forward batch is set for this execution")
        return backend.batch

    def sglang_core(mixed, a, b, output, layer, batch):
        backend.sglang_cores.append((mixed, a, b, output, layer, batch))
        output.fill_(1)

    modules = {
        "sglang.srt.model_executor.forward_batch_info": {"ForwardMode": ForwardMode},
        "sglang.srt.model_executor.forward_context": {
            "get_attn_backend": lambda: SimpleNamespace(linear_attn_backend=backend)
        },
        "sglang.srt.model_executor.runner_utils.forward_batch": {"get_forward_batch": published},
        "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph": {
            "is_in_breakable_cuda_graph": lambda: backend.bcg,
            "eager_on_graph": eager_on_graph,
        },
        "sglang.srt.layers.radix_linear_attention": {"_linear_attention_with_output_impl": sglang_core},
        "sglang.srt.runtime_context": {
            "get_lora": lambda: SimpleNamespace(enable_lora=False, lora_paths=None)
        },
        "sglang.srt.layers.quantization.fp8_utils": {
            "apply_fp8_linear": apply_fp8_linear,
            "per_token_group_quant_fp8": per_token_group_quant_fp8,
        },
    }
    for name, attrs in modules.items():
        stand_in = ModuleType(name)
        stand_in.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, stand_in)
    backend.cache = cache
    return backend


@pytest.fixture
def ops(monkeypatch):
    core = Op(torch.zeros(ROWS, HEADS, DIM, dtype=torch.bfloat16))
    norm = Op((torch.zeros(ROWS, WIDTH, dtype=torch.float8_e4m3fn), torch.ones(ROWS, 1)))
    monkeypatch.setattr(api, "gdn_prefill_core", core)
    monkeypatch.setattr(api, "gdn_sigmoid_norm_token_fp8_quant", norm)
    # the single sigmoid-gate prefill op, declining every call it is asked
    single = Op(None, ask=FallbackReason.NO_WORKLOAD)
    monkeypatch.setattr(api, "gdn_prefill_sigmoid_gate", single)
    return SimpleNamespace(core=core, norm=norm, single=single)


def prefill(layer, sglang):
    return GDN_FORWARD(layer, torch.zeros(ROWS, 2560, dtype=torch.bfloat16), sglang.batch)


def test_a_prefill_runs_the_core_and_the_gated_norm_ops(sglang, ops):
    """The core op takes the batch's slots, boundaries and prefix flags, no tracking, and writes the
    layer's core rows; the norm op reads them and the Z columns in place; out_proj's GEMM takes its
    values and scales; both input projections take one quantization of the rows."""
    layer = Layer()
    out = prefill(layer, sglang)
    assert out.shape == (ROWS, 2560)
    (call,) = ops.core.calls
    meta = sglang.forward_metadata
    assert call["cache_indices"] is meta.mamba_cache_indices and call["cu_seqlens"] is meta.query_start_loc
    assert call["conv_state"] is sglang.cache.conv[0] and call["delta_state"] is sglang.cache.temporal
    assert call["has_initial_state"].tolist() == [False, True]
    assert call["track_chunk_idx"].tolist() == [-1, -1]
    assert call["track_state"].shape == (2, HEADS, DIM, DIM) and call["track_state"].dtype == torch.float32
    assert call["scale"] == DIM**-0.5 and call["projected_qkvz"].shape == (ROWS, CONV + WIDTH)
    (norm,) = ops.norm.calls
    assert norm["core"].data_ptr() == call["core"].data_ptr() and norm["core"].shape == (ROWS, HEADS, DIM)
    gate = norm["gate"]
    assert gate.shape == (ROWS, HEADS, DIM) and gate.stride(0) == CONV + WIDTH
    assert gate.data_ptr() == call["projected_qkvz"].data_ptr() + CONV * call["projected_qkvz"].element_size()
    assert norm["gate_storage"] == "strided_rows"
    (quantized,) = sglang.quantized
    assert quantized[1] == 2560 and layer.input_proj_calls == 0
    (qkvz, ba, out_proj) = sglang.gemms
    values, scales = ops.norm.result
    assert out_proj[0] is values and out_proj[1] is scales and out_proj[2] is layer.out_proj.weight
    assert not sglang.sglang_cores and not sglang.tracked


def test_prefix_cache_tracking_wraps_the_core_op(sglang, ops):
    """With tracked rows: their convolution inputs go to the tracked conv slots before the op, the
    op snapshots the states at sglang's chunks into an FP32 buffer, and sglang's tracking copies
    them after it."""
    meta = sglang.forward_metadata
    meta.has_mamba_track_mask = True
    meta.track_ssm_h_src = torch.tensor([1])
    meta.track_ssm_h_batch_src = torch.tensor([1])
    meta.track_chunk_idx = torch.tensor([-1, 0], dtype=torch.int32)
    meta.track_conv_indices = torch.tensor([[2, 3, 4]])
    meta.conv_states_mask_indices = torch.tensor([8])
    prefill(Layer(), sglang)
    (call,) = ops.core.calls
    assert call["track_chunk_idx"] is meta.track_chunk_idx
    rows = call["projected_qkvz"][[2, 3, 4], :CONV].transpose(0, 1)
    assert torch.equal(sglang.cache.conv[0][8], rows)
    ((h, ssm, tracked_meta, buffer),) = sglang.tracked
    assert h is None and ssm is sglang.cache.temporal and tracked_meta is meta
    assert buffer is call["track_state"]


def test_a_breakable_graph_runs_the_core_in_an_eager_break(sglang, ops):
    """While a breakable prefill CUDA graph records the layer, the core runs in an eager break that
    writes the layer's core rows and returns nothing, with no host setup at capture; only the break
    asks the core op, for the batch it runs."""
    sglang.bcg = True
    prefill(Layer(), sglang)
    ((inner, on_capture, options, args),) = sglang.breaks
    assert on_capture is None and not options
    assert len(ops.core.calls) == 1 and len(ops.core.asked) == 1
    (norm,) = ops.norm.calls
    assert norm["core"].data_ptr() == args[3].data_ptr()


def test_a_graph_that_runs_sglangs_linear_extend_inside_it_stays_on_sglang(sglang, ops, monkeypatch):
    """Where sglang captures the linear extend inside the breakable prefill graph (its static tables
    set), the batch's prefix-cache tracking is in those tables and the layer has no break: the route
    leaves the layer to sglang."""
    sglang.bcg = True
    sglang.prefill_graph_metadata = object()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert prefill(Layer(), sglang) is FallbackReason.OUT_OF_CONTRACT
    assert not sglang.breaks and not ops.core.asked and not ops.core.calls and not ops.norm.calls
    assert not sglang.gemms


def test_a_replayed_batch_the_core_op_declines_runs_sglangs_core(sglang, ops):
    """In the break, a replayed batch the core op does not take (here a multi-item scoring batch)
    runs sglang's own core on the layer's split projections; the norm op still follows."""
    sglang.bcg = True
    sglang.mis_metadata = object()
    prefill(Layer(), sglang)
    assert not ops.core.calls
    ((mixed, a, b, output, layer_attn, batch),) = sglang.sglang_cores
    assert mixed.shape == (ROWS, CONV) and a.shape == b.shape == (ROWS, HEADS)
    assert output.shape == (1, ROWS, HEADS, DIM) and batch is sglang.batch
    (norm,) = ops.norm.calls
    assert norm["core"].data_ptr() == output.data_ptr()


def test_outside_a_graph_a_batch_the_core_op_declines_goes_to_the_sigmoid_gate_op(sglang, ops):
    """Eagerly, the route asks the core op first; declined, before any projection, the batch goes to
    the single sigmoid-gate op, whose reason comes back when it declines too."""
    ops.core.ask = FallbackReason.OUT_OF_CONTRACT
    layer = Layer()
    assert prefill(layer, sglang) is FallbackReason.NO_WORKLOAD
    assert ops.single.asked and not ops.single.calls
    assert not ops.core.calls and not ops.norm.calls and not sglang.gemms and layer.input_proj_calls == 0


@pytest.mark.parametrize("case", ["conv_bias", "sharded_out_proj", "block_fp8_out_proj", "other_graph"])
def test_other_layers_and_graphs_leave_the_two_ops(sglang, ops, monkeypatch, case):
    """A convolution bias, an out_proj sharded over ranks or without per-token activations: neither
    op runs and the sigmoid-gate op is asked; a capture by another prefill graph stays on sglang."""
    layer = Layer(gate="swish" if case == "swish_gate" else "sigmoid")
    if case == "conv_bias":
        layer.attn.bias = torch.zeros(CONV)
    elif case == "sharded_out_proj":
        layer.out_proj.tp_group = SimpleNamespace(rank_in_group=0, world_size=2)
    elif case == "block_fp8_out_proj":
        layer.out_proj.scheme.per_token = False
    elif case == "other_graph":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    other_graph = case == "other_graph"
    expected = FallbackReason.OUT_OF_CONTRACT if other_graph else FallbackReason.NO_WORKLOAD
    assert prefill(layer, sglang) is expected
    assert bool(ops.single.asked) is not other_graph and not ops.single.calls
    assert not ops.core.calls and not ops.norm.calls and not sglang.gemms
