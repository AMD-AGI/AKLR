# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's draft context K / V route (CPU): a call where vLLM's fused path would run goes to ergo_draft_context_kv with
the model's own weights, the layers' caches in order, a bf16 copy of the RoPE table made once, the rows' positions
and their one shared slot mapping; anything else, and a call the dispatcher declines, is vLLM's."""

from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.ergo import context_kv
from aklr.plugins.vllm.models.ergo.draft_context_kv.contract import CACHES

(ROUTE,) = (declared.route for declared in hook.routes() if declared.route.__module__ == context_kv.__name__)
D, LAYERS = 128, 5


def model(rows=7, layers=LAYERS, cache_dtype=torch.bfloat16, **overrides):
    """The draft's DFlashQwen3Model as the route reads it, after _build_fused_kv_buffers, and a step's context. The
    model's attributes are vLLM's own names; ``fields`` holds them, so the tests read what the model was given."""
    fields = {
        "_fused_kv_weight": torch.zeros(LAYERS * 2 * D, context_kv.HIDDEN, dtype=torch.bfloat16),
        "_fused_kv_bias": None,
        "_attn_layers": [
            SimpleNamespace(kv_cache=torch.zeros(4, 1, 64, 2 * D, dtype=cache_dtype)) for _ in range(layers)
        ],
        "_num_kv_heads": 1,
        "_head_dim": D,
        "_rope_head_size": D,
        "_rope_is_neox": True,
        "_rope_cos_sin_cache": torch.ones(100, D, dtype=torch.float32),
        "_hidden_norm_weight": torch.ones(context_kv.HIDDEN, dtype=torch.bfloat16),
        "_k_norm_weights": torch.ones(LAYERS, D, dtype=torch.bfloat16),
        "_rms_norm_eps": 1e-12,
        "layers": [SimpleNamespace(self_attn=SimpleNamespace())],
    }
    fields.update(overrides)
    m = SimpleNamespace(**fields)
    states = torch.zeros(rows, context_kv.HIDDEN, dtype=torch.bfloat16)
    positions = torch.arange(rows + 3)
    slots = torch.arange(rows + 3)
    return m, fields, states, positions, slots


@pytest.fixture
def op(monkeypatch):
    calls = []

    def ergo_draft_context_kv(*args, **kwargs):
        calls.append((args, kwargs))
        return {"kv": kwargs["kv"]}

    monkeypatch.setattr(context_kv.api, "ergo_draft_context_kv", ergo_draft_context_kv)
    return calls


def test_the_call_goes_to_the_op_with_the_models_own_tensors(op):
    m, fields, states, positions, slots = model()
    assert ROUTE(m, states, positions, slots) is None
    assert ROUTE(m, states, positions, [slots] * LAYERS) is None
    (args, kwargs), _ = op
    s, norm, weight, k_norm, cos_sin, pos, slot = args
    assert s is states and norm is fields["_hidden_norm_weight"] and weight is fields["_fused_kv_weight"]
    assert k_norm is fields["_k_norm_weights"] and cos_sin.dtype == torch.bfloat16
    assert torch.equal(cos_sin, fields["_rope_cos_sin_cache"].bfloat16())
    assert torch.equal(pos, positions[:7]) and torch.equal(slot, slots[:7])
    assert [kwargs[n] for n in CACHES] == [a.kv_cache for a in fields["_attn_layers"]]
    assert kwargs["eps"] == 1e-12 and kwargs["kv"].shape == (7, LAYERS * 2 * D)
    # the bf16 table is made once a model
    assert op[1][0][4] is cos_sin


def test_the_speculators_slices_of_one_groups_row_are_one_mapping(op):
    """DFlashSpeculator._precompute_context_kv hands a draft that names its KV cache layers one slice of its group's
    row a layer, a new tensor each time."""
    m, _, states, positions, _ = model()
    rows = torch.arange(2 * 10).view(2, 10)  # _context_slot_mappings: [groups, max tokens]
    slices = [rows[0][0:10] for _ in range(LAYERS)]
    assert len({id(s) for s in slices}) == LAYERS
    assert ROUTE(m, states, positions, slices) is None
    ((args, _),) = op
    assert torch.equal(args[6], rows[0][:7])


@pytest.mark.parametrize(
    "slices",
    [
        pytest.param(lambda rows: [rows[0][0:10]] * (LAYERS - 1) + [rows[1][0:10]], id="another group's row"),
        pytest.param(lambda rows: [rows[0][0:10]] * (LAYERS - 1) + [rows[0][1:11]], id="another start"),
        pytest.param(lambda rows: [rows[0][0:10]] * (LAYERS - 1) + [rows[0][0:9]], id="another length"),
        pytest.param(lambda rows: [rows[0][0:10]] * (LAYERS - 1) + [None], id="a layer without one"),
    ],
)
def test_slices_that_are_not_one_mapping_are_vllms(op, slices):
    m, _, states, positions, _ = model()
    rows = torch.arange(2 * 11).view(2, 11)
    assert ROUTE(m, states, positions, slices(rows)) is FallbackReason.NO_WORKLOAD and not op


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("a dummy run", FallbackReason.NO_WORKLOAD),
        ("layers with slot mappings of their own", FallbackReason.NO_WORKLOAD),
        ("float32 states", FallbackReason.OUT_OF_CONTRACT),
        ("no fused weight (quantized)", FallbackReason.OUT_OF_CONTRACT),
        ("a bias", FallbackReason.OUT_OF_CONTRACT),
        ("a V scale", FallbackReason.OUT_OF_CONTRACT),
        ("fp8 caches", FallbackReason.OUT_OF_CONTRACT),
        ("four layers", FallbackReason.OUT_OF_CONTRACT),
        ("partial RoPE", FallbackReason.OUT_OF_CONTRACT),
    ],
)
def test_otherwise_vllms_own(op, case, reason):
    made = {
        "no fused weight (quantized)": {"_fused_kv_weight": None},
        "a bias": {"_fused_kv_bias": torch.zeros(LAYERS * 2 * D)},
        "fp8 caches": {"cache_dtype": torch.float8_e4m3fn},
        "four layers": {"layers": 4},
        "partial RoPE": {"_rope_head_size": D // 2},
    }
    m, _, states, positions, slots = model(**made.get(case, {}))
    slot_mapping = slots
    if case == "a dummy run":
        slot_mapping = None
    if case == "layers with slot mappings of their own":
        slot_mapping = [slots.clone() for _ in range(LAYERS)]
    if case == "float32 states":
        states = states.float()
    if case == "a V scale":
        m.layers[0].self_attn.v_scale = torch.ones(())
    # a FallbackReason is the route's whole answer: the hook then runs vLLM's own (tests/plugins/vllm/test_hook.py)
    assert ROUTE(m, states, positions, slot_mapping) is reason and not op


def test_a_call_the_dispatcher_declines_is_vllms(monkeypatch):
    monkeypatch.setattr(context_kv.api, "ergo_draft_context_kv", lambda *a, **k: FallbackReason.NO_WORKLOAD)
    m, _, states, positions, slots = model(rows=21)
    assert ROUTE(m, states, positions, slots) is FallbackReason.NO_WORKLOAD
