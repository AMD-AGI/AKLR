# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Qwen3.5 GDN route under sglang 1.0.0's ReplaySSM spec ring, on stand-ins: a Qwen3.8 layer
(sigmoid output gate, Quark per-token FP8 projections) verifies a draft chain on the replay op,
handed the layer's ring pools, the requests' ring rows and the shared cursors; its input projections share
one per-token quantization; out_proj's GEMM takes the op's per-row FP8 values and scales. Other
layouts of the ring, an FP32 checkpoint or another gate stay on sglang."""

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

ROWS, HEADS, KEY_HEADS, DIM, L = 8, 6, 2, 128, 16
CONV = 2 * KEY_HEADS * DIM + HEADS * DIM


class ForwardMode(enum.Enum):
    DECODE = 1
    EXTEND = 2
    TARGET_VERIFY = 3


class QuarkW8A8Fp8:
    per_token, weight_qscheme, cutlass_fp8_supported = True, "per_channel", False


class Op:
    """The replay op's api: takes every call, records what it was handed."""

    def __init__(self, result, ask=None):
        self.result, self.ask, self.asked, self.calls = result, ask, 0, []

    def fallback_reason(self, **kwargs):
        self.asked += 1
        return self.ask

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


class Linear:
    def __init__(self, out_features):
        self.scheme = self.quant_method = QuarkW8A8Fp8()
        self.weight = torch.empty(2560, out_features)
        self.weight_scale = torch.ones(out_features, 1)
        self.input_scale = self.bias = None


class Layer:
    def __init__(self, gate="sigmoid", packed=False):
        self.in_proj_qkvz, self.in_proj_ba, self.out_proj = (
            Linear(CONV + HEADS * DIM),
            Linear(2 * HEADS),
            Linear(2560),
        )
        self.attn = SimpleNamespace(
            activation="silu", layer_id=3, head_k_dim=DIM, conv_weights=torch.zeros(CONV, 4)
        )
        self.norm = SimpleNamespace(
            activation=gate, eps=1e-6, weight=torch.zeros(DIM), norm_before_gate=True, group_size=None
        )
        self.head_v_dim = DIM
        self.A_log, self.dt_bias = torch.zeros(HEADS), torch.zeros(HEADS)
        self._fused_in_proj_weight = torch.zeros(1) if packed else None
        self.projections = torch.randn(ROWS, CONV + HEADS * DIM), torch.randn(ROWS, 2 * HEADS)
        self.input_proj_calls = 0

    def _forward_input_proj(self, hidden_states):
        self.input_proj_calls += 1
        return self.projections


@pytest.fixture
def sglang(monkeypatch):
    """sglang 1.0.0's modules the route imports, as stand-ins; returns its attention backend."""
    window = torch.zeros(1, 5, CONV, 6)  # one GDN layer, global layer 3
    cache = SimpleNamespace(
        conv=[torch.zeros(9, CONV, 3)],
        temporal=torch.zeros(9, HEADS, DIM, DIM, dtype=torch.bfloat16),
        replayssm_d=torch.zeros(5, HEADS, L, DIM, dtype=torch.bfloat16),
        replayssm_rawv=torch.zeros(5, HEADS, L, DIM, dtype=torch.bfloat16),
        replayssm_k=torch.zeros(5, KEY_HEADS, L, DIM, dtype=torch.bfloat16),
        replayssm_rawk=torch.zeros(5, KEY_HEADS, L, DIM, dtype=torch.bfloat16),
        replayssm_g=torch.zeros(5, HEADS, L),
        replayssm_beta=None,
        intermediate_ssm=None,
        intermediate_conv_window=[window[0].as_strided((5, 4, CONV, 3), (CONV * 6, 1, 6, 1))],
    )
    pool = SimpleNamespace(
        _intermediate_conv_window_phys=[window],
        replayssm_cache_base=torch.zeros(5, dtype=torch.int32),
        replayssm_spec_write_pos=torch.zeros(5, dtype=torch.int32),
        replayssm_is_kda=False,
        replayssm_spec_fold=False,
    )
    backend = SimpleNamespace(
        forward_metadata=SimpleNamespace(
            mamba_cache_indices=torch.tensor([4, 7, -1], dtype=torch.int32),
            # each request's ring row: its request row, or its request sub-pool unit (unified memory)
            replayssm_ring_indices=torch.tensor([3, 1, 0], dtype=torch.int32),
            retrieve_parent_token=None,
        ),
        # the state pool the layer router binds, the layer's state and its index in that pool
        state_pool=pool,
        state_layer=lambda layer_id: SimpleNamespace(view=pool, view_layer_id=layer_id - 3),
        state_layer_cache=lambda layer_id: cache,
        mis_metadata=None,
        verify_intermediate_state_indices=torch.arange(5, dtype=torch.int32),
        gemms=[],
        quantized=[],
    )

    def apply_fp8_linear(values, weight, weight_scale, input_scale=None, **kwargs):
        backend.gemms.append((values, input_scale, weight))
        return torch.zeros(values.shape[0], weight.shape[1])

    def per_token_group_quant_fp8(x, group_size):
        backend.quantized.append((x, group_size))
        return torch.zeros(x.shape, dtype=torch.float8_e4m3fn), torch.ones(x.shape[0], 1)

    modules = {
        "sglang.srt.model_executor.forward_batch_info": {"ForwardMode": ForwardMode},
        "sglang.srt.model_executor.forward_context": {
            "get_attn_backend": lambda: SimpleNamespace(linear_attn_backend=backend)
        },
        "sglang.srt.runtime_context": {
            "get_lora": lambda: SimpleNamespace(enable_lora=False, lora_paths=None)
        },
        "sglang.srt.layers.attention.linear.utils": {"pp_spec_stable_rows_enabled": lambda: False},
        "sglang.srt.layers.quantization.fp8_utils": {
            "apply_fp8_linear": apply_fp8_linear,
            "per_token_group_quant_fp8": per_token_group_quant_fp8,
        },
    }
    for name, attrs in modules.items():
        stand_in = ModuleType(name)
        stand_in.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, stand_in)
    backend.cache, backend.pool, backend.window = cache, pool, window
    return backend


@pytest.fixture
def replay_op(monkeypatch):
    op = Op((torch.zeros(ROWS, HEADS * DIM, dtype=torch.float8_e4m3fn), torch.ones(ROWS, 1)))
    monkeypatch.setattr(api, "gdn_replay_verify_token_fp8_quant", op)
    return op


def verify(layer, hidden=None, *, layout=None):
    batch = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        spec_info=SimpleNamespace(draft_token_num=4),
        ragged_verify_layout=layout,
        # the request table's rows, which the ring rows need not be
        req_pool_indices=torch.tensor([8, 6, 5], dtype=torch.int64),
    )
    return GDN_FORWARD(
        layer, torch.zeros(ROWS, 2560, dtype=torch.bfloat16) if hidden is None else hidden, batch
    )


def test_a_draft_chain_verifies_on_the_replay_op(sglang, replay_op):
    """The replay op, handed the requests' slots, ring rows and window rows, the layer's ring
    pools and conv window buffer and the shared cursors; out_proj's GEMM takes its values and
    scales; both input projections take one quantization of the rows."""
    layer = Layer()
    out = verify(layer)
    assert out.shape == (ROWS, 2560)
    assert replay_op.asked == 1
    (call,) = replay_op.calls
    cache, pool = sglang.cache, sglang.pool
    for name, pooled in (
        ("ring_d", cache.replayssm_d),
        ("ring_d_lo", cache.replayssm_rawv),
        ("ring_k", cache.replayssm_k),
        ("ring_k_lo", cache.replayssm_rawk),
        ("ring_g", cache.replayssm_g),
        ("write_pos", pool.replayssm_spec_write_pos),
        ("cache_base", pool.replayssm_cache_base),
        ("delta_state", cache.temporal),
    ):
        assert call[name] is pooled, name
    assert call["replay_indices"].tolist() == [3, 1]
    assert call["cache_indices"].tolist() == [4, 7]
    assert call["inter_indices"].tolist() == [0, 1]
    assert call["inter_conv"].data_ptr() == sglang.window.data_ptr()
    assert call["inter_conv"].shape == (5, CONV, 6)
    assert call["projection_storage"] == "row_major" and call["draft_tokens"] == 4
    # one quantization of the rows, three GEMMs: qkvz and ba on it, out_proj on the op's FP8 rows
    (quantized,) = sglang.quantized
    assert quantized[1] == 2560 and layer.input_proj_calls == 0
    (qkvz, ba, out_proj) = sglang.gemms
    assert qkvz[0] is ba[0] and qkvz[1] is ba[1]
    assert qkvz[2] is layer.in_proj_qkvz.weight and ba[2] is layer.in_proj_ba.weight
    values, scales = replay_op.result
    assert out_proj[0] is values and out_proj[1] is scales and out_proj[2] is layer.out_proj.weight


def test_a_tuple_input_takes_sglangs_own_projections(sglang, replay_op):
    """A (bf16, fp8, scale) input from a fused AR+quant producer goes through sglang's projections."""
    layer = Layer()
    hidden = (torch.zeros(ROWS, 2560, dtype=torch.bfloat16), None, None)
    verify(layer, hidden)
    assert layer.input_proj_calls == 1 and not sglang.quantized
    (call,) = replay_op.calls
    assert call["projected_qkvz"] is layer.projections[0]


@pytest.mark.parametrize(
    "case", ["fp32_checkpoint", "swish_gate", "kda", "fold_ring", "beta_ring", "no_ring"]
)
def test_other_rings_and_layers_stay_on_sglang(sglang, replay_op, case):
    """An FP32 checkpoint (no fold at every commit), another output gate, KDA's or the
    fold-every-commit raw ring, a ring keeping exact betas, or no ring: the replay op is not asked."""
    layer = Layer(gate="swish" if case == "swish_gate" else "sigmoid")
    cache, pool = sglang.cache, sglang.pool
    if case == "fp32_checkpoint":
        cache.temporal = cache.temporal.float()
    elif case == "kda":
        pool.replayssm_is_kda = True
    elif case == "fold_ring":
        pool.replayssm_spec_fold = True
    elif case == "beta_ring":
        cache.replayssm_beta = torch.zeros(5, HEADS, L)
    elif case == "no_ring":
        pool.replayssm_cache_base = None
    assert verify(layer) is FallbackReason.OUT_OF_CONTRACT
    assert replay_op.asked == 0 and not replay_op.calls
    assert not sglang.gemms and layer.input_proj_calls == 0


@pytest.mark.parametrize(
    "case", ["tree_draft", "out_proj_input_scale", "block_fp8_out_proj", "dense_window", "sharded_out_proj"]
)
def test_other_drafts_windows_and_out_projs_stay_on_sglang(sglang, replay_op, case):
    """A tree draft, an out_proj with a static input scale or without per-token activations, a conv
    window sglang keeps per draft token, or an out_proj sharded over ranks (its own forward reduces
    the ranks' outputs): the replay op is not asked."""
    layer = Layer()
    if case == "tree_draft":
        sglang.forward_metadata.retrieve_parent_token = torch.zeros(3, 4, dtype=torch.int64)
    elif case == "out_proj_input_scale":
        layer.out_proj.input_scale = torch.ones(1)
    elif case == "block_fp8_out_proj":
        layer.out_proj.scheme.per_token = False
    elif case == "dense_window":
        sglang.cache.intermediate_conv_window = sglang.cache.intermediate_conv_window * 2
    elif case == "sharded_out_proj":
        layer.out_proj.tp_group = SimpleNamespace(rank_in_group=0, world_size=2)
    assert verify(layer) is FallbackReason.OUT_OF_CONTRACT
    assert replay_op.asked == 0 and not replay_op.calls
    assert not sglang.gemms and layer.input_proj_calls == 0


@pytest.mark.parametrize("case", ["fp32_rows", "packed_weight", "static_input_scale", "block_fp8_ba"])
def test_other_input_projections_stay_sglangs_own(sglang, replay_op, case):
    """Rows that are not BF16, a packed input-projection weight, or a projection with a static input
    scale or without per-token activations: sglang's own projections run, nothing is quantized here."""
    layer = Layer(packed=case == "packed_weight")
    hidden = None
    if case == "fp32_rows":
        hidden = torch.zeros(ROWS, 2560)
    elif case == "static_input_scale":
        layer.in_proj_qkvz.input_scale = torch.ones(1)
    elif case == "block_fp8_ba":
        layer.in_proj_ba.scheme = SimpleNamespace(per_token=False, weight_qscheme="per_channel")
    verify(layer, hidden)
    assert layer.input_proj_calls == 1 and not sglang.quantized
    (call,) = replay_op.calls
    assert call["projected_qkvz"] is layer.projections[0] and call["projected_ba"] is layer.projections[1]


def test_a_declined_call_runs_nothing(sglang, monkeypatch):
    """When the op declines the call, the route hands its reason back before any projection runs."""
    op = Op(None, ask=FallbackReason.NO_WORKLOAD)
    monkeypatch.setattr(api, "gdn_replay_verify_token_fp8_quant", op)
    layer = Layer()
    assert verify(layer) is FallbackReason.NO_WORKLOAD
    assert not op.calls and not sglang.gemms and not sglang.quantized and layer.input_proj_calls == 0


def test_ragged_batches_skip_replay_even_with_whole_chain_row_counts(sglang, replay_op):
    layer = Layer()
    assert verify(layer, layout=object()) is FallbackReason.OUT_OF_CONTRACT
    assert replay_op.asked == 0 and layer.input_proj_calls == 0
