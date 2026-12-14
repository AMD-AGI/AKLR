# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3.1's DSpark context K/V route (``MiniMaxM3DSparkModel.precompute_and_store_context_kv``) on stand-ins
of vLLM's draft model: the op asked first, vLLM's projection made once, the op on its output and the draft layers'
caches, a tensor each, however vLLM allocated them; every call the op does not take is vLLM's whole."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.minimax_m3.dspark_ctx_kv import api
from aklr.plugins.vllm.models.minimax_m3.dspark_ctx_kv.contract import MINIMAX_M3_DSPARK_CTX_KV

LAYERS, HEADS, HEAD_DIM, BLOCKS, BLOCK_SIZE, TOKENS, EPS = 5, 1, 128, 2, 16, 8, 1e-6
WEIGHTS = torch.zeros(LAYERS, HEAD_DIM, dtype=torch.bfloat16)
TABLE = torch.zeros(64, 64, dtype=torch.bfloat16)


class _Op:
    """The op's stand-in: its answer when asked, and the calls it took."""

    def __init__(self, log, reason=None, result=None):
        self.log, self.reason, self.result = log, reason, result

    def fallback_reason(self, *args):
        self.log.append(("asked", args))
        return self.reason

    def __call__(self, *args):
        self.log.append(("op", args))
        return self.result


def _caches(allocation="together"):
    """Each layer's [blocks, heads, block_size, 2 * head_dim] byte cache: views of one allocation, layer after layer
    (vLLM's layer-outermost layout); an allocation a layer; or, as vLLM 0.35's extensible KV cache backs them, a
    storage a layer over its own granule-padded segment of one reservation, the next layer a padding apart."""
    shape = (BLOCKS, HEADS, BLOCK_SIZE, 2 * HEAD_DIM)
    if allocation == "together":
        return list(torch.zeros(LAYERS, *shape, dtype=torch.uint8))
    if allocation == "apart":
        return [torch.zeros(shape, dtype=torch.uint8) for _ in range(LAYERS)]
    size = BLOCKS * HEADS * BLOCK_SIZE * 2 * HEAD_DIM
    segment = 2 * size  # a layer's region rounded up to the granule
    reservation = np.zeros(LAYERS * segment, dtype=np.uint8)
    return [
        torch.from_numpy(reservation[i * segment : i * segment + size]).view(shape) for i in range(LAYERS)
    ]


def _attention(cache, **change):
    """A draft layer's Attention: TRITON_ATTN at an fp8 cache, unit scales."""
    fields = dict(
        kv_cache=cache,
        kv_cache_dtype="fp8",
        attn_backend=SimpleNamespace(get_name=lambda: "TRITON_ATTN"),
        _k_scale_float=1.0,
        _v_scale_float=1.0,
    )
    return SimpleNamespace(**{**fields, **change})


def _model(log, caches=None, attention=None, **change):
    """MiniMaxM3DSparkModel with its fused buffers built: its projection logs the call and hands a tensor the test
    can tell."""
    projected = torch.ones(TOKENS, LAYERS, 2, HEADS, HEAD_DIM, dtype=torch.bfloat16)
    layer = SimpleNamespace(
        self_attn=SimpleNamespace(k_norm=SimpleNamespace(variance_epsilon=EPS), v_scale=None)
    )
    fields = dict(
        _num_attn_layers=LAYERS,
        _num_kv_heads=HEADS,
        _head_dim=HEAD_DIM,
        _rope_head_size=HEAD_DIM,
        _rope_is_neox=True,
        _rms_norm_eps=EPS,
        _k_norm_weights=WEIGHTS,
        _rope_cos_sin_cache=TABLE,
        layers=[layer] * LAYERS,
        _attn_layers=[_attention(c, **(attention or {})) for c in (caches or _caches())],
        _project_context_kv_token_major=lambda states, *dims: log.append(("project", dims)) or projected,
    )
    return SimpleNamespace(**{**fields, **change}), projected


def _route():
    (route,) = [
        r.route
        for r in hook.routes()
        if r.callee.endswith("MiniMaxM3DSparkModel.precompute_and_store_context_kv")
    ]
    return route


def _states(dtype=torch.bfloat16):
    return torch.zeros(TOKENS, 6144, dtype=dtype)


SLOTS = torch.arange(TOKENS, dtype=torch.int64)
POSITIONS = torch.arange(TOKENS, dtype=torch.int64)


def test_the_op_answers_for_every_count_of_context_tokens():
    """Serving calls the write at a CUDA graph's width (padding rows included) or at a prefill's token count, any of
    them; the kernel guards its rows, so a schema serving one count serves them all."""
    tokens = MINIMAX_M3_DSPARK_CTX_KV.axes["n_tokens"]
    assert tokens.is_var and tokens.any_size
    assert (tokens.lo, tokens.hi) == (1, 65536)


def test_the_route_is_on_the_minimax_draft_models_context_kv_write_for_vllm_0_35():
    (route,) = [r for r in hook.routes() if r.route is _route()]
    assert (
        route.callee
        == "vllm.models.minimax_m3.common.dspark.MiniMaxM3DSparkModel.precompute_and_store_context_kv"
    )
    assert (
        route.caller
        == "vllm.model_executor.models.qwen3_dflash.DFlashQwen3ForCausalLM.precompute_and_store_context_kv"
    )
    assert route.versions == ("0.35.0",)


@pytest.mark.parametrize("allocation", ["together", "apart", "segments"])
@pytest.mark.parametrize("slots", [SLOTS, [SLOTS] * LAYERS], ids=["one_tensor", "the_same_tensor_a_layer"])
def test_where_the_op_serves_it_takes_vllms_projection_and_the_draft_layers_caches(
    monkeypatch, slots, allocation
):
    log = []
    op = _Op(log)
    monkeypatch.setattr(api, "minimax_m3_dspark_ctx_kv", op)
    caches = _caches(allocation)
    if allocation == "segments":  # as served: a storage a layer, the layers not end to end
        assert len({c.untyped_storage().data_ptr() for c in caches}) == LAYERS
        assert caches[1].data_ptr() - caches[0].data_ptr() != caches[0].numel()
    model, projected = _model(log, caches)
    assert _route()(model, _states(), POSITIONS, slots) is None
    # asked before the projection runs; the projection once, at the draft's dims; then the op
    assert [entry[0] for entry in log] == ["asked", "project", "op"]
    asked, (_, dims), (_, args) = log[0][1], log[1], log[2]
    assert asked[0].shape == projected.shape and asked[0].dtype == torch.bfloat16
    assert dims == (TOKENS, LAYERS, HEADS, HEAD_DIM)
    assert args[0] is projected
    assert (
        args[1] is WEIGHTS
        and args[2] is TABLE
        and args[3] is POSITIONS
        and args[4] is SLOTS
        and args[10] == EPS
    )
    # each layer's cache as an fp8 tensor over its bytes, in layer order
    kv_caches = args[5:10]
    assert all(c.dtype == torch.float8_e4m3fn for c in kv_caches)
    assert all(c.shape == (BLOCKS, HEADS, BLOCK_SIZE, 2 * HEAD_DIM) for c in kv_caches)
    assert [c.data_ptr() for c in kv_caches] == [c.data_ptr() for c in caches]
    assert asked[1:] == args[1:]


def test_where_the_op_is_not_asked_to_serve_the_call_is_vllms_before_the_projection(monkeypatch):
    log = []
    monkeypatch.setattr(api, "minimax_m3_dspark_ctx_kv", _Op(log, reason=FallbackReason.NO_WORKLOAD))
    model, _ = _model(log)
    assert _route()(model, _states(), POSITIONS, SLOTS) is FallbackReason.NO_WORKLOAD
    assert [entry[0] for entry in log] == ["asked"]


def test_a_refusal_at_the_call_is_handed_back(monkeypatch):
    log = []
    monkeypatch.setattr(api, "minimax_m3_dspark_ctx_kv", _Op(log, result=FallbackReason.OUT_OF_CONTRACT))
    model, _ = _model(log)
    assert _route()(model, _states(), POSITIONS, SLOTS) is FallbackReason.OUT_OF_CONTRACT


@pytest.mark.parametrize(
    ("call", "model", "attention", "caches"),
    [
        # a dummy run: no slots, nothing stored
        ({"slots": None}, {}, {}, None),
        # draft layers in several KV cache groups
        ({"slots": [SLOTS, SLOTS.clone(), SLOTS, SLOTS, SLOTS]}, {}, {}, None),
        ({"slots": [SLOTS, None, SLOTS, SLOTS, SLOTS]}, {}, {}, None),
        ({"dtype": torch.float16}, {}, {}, None),
        ({}, {"_rope_is_neox": False}, {}, None),
        ({}, {"_rope_head_size": 64}, {}, None),
        (
            {},
            {"layers": [SimpleNamespace(self_attn=SimpleNamespace(k_norm=None, v_scale=2.0))] * LAYERS},
            {},
            None,
        ),
        ({}, {"_rms_norm_eps": 1e-5}, {}, None),
        ({}, {}, {"kv_cache_dtype": "auto"}, None),
        ({}, {}, {"kv_cache_dtype": "fp8_per_token_head"}, None),
        ({}, {}, {"attn_backend": SimpleNamespace(get_name=lambda: "ROCM_AITER_FA")}, None),
        ({}, {}, {"_k_scale_float": 0.5}, None),
        ({}, {}, {"_v_scale_float": 2.0}, None),
        # not the op's five layers
        ({}, {}, {}, "four_layers"),
        # a cache not contiguous, or of another shape than the first's
        ({}, {}, {}, "strided"),
        ({}, {}, {}, "another_shape"),
    ],
    ids=[
        "dummy_run",
        "slots_a_group",
        "a_layer_without_slots",
        "fp16_states",
        "gptj_rope",
        "rope_on_part_of_the_head",
        "v_scaled",
        "another_eps",
        "bf16_cache",
        "per_token_head_fp8",
        "another_backend",
        "k_scaled",
        "v_scale_not_one",
        "four_layers",
        "strided_cache",
        "a_cache_of_another_shape",
    ],
)
def test_what_the_op_does_not_take_is_vllms_whole_call(monkeypatch, call, model, attention, caches):
    log = []
    monkeypatch.setattr(api, "minimax_m3_dspark_ctx_kv", _Op(log))
    stand_in, _ = _model(log, _odd_caches(caches), attention, **model)
    slots = call.get("slots", SLOTS)
    result = _route()(stand_in, _states(call.get("dtype", torch.bfloat16)), POSITIONS, slots)
    assert result is FallbackReason.OUT_OF_CONTRACT and log == []


def _odd_caches(kind):
    """The draft layers' caches, but for one way the op does not take them (None: as vLLM allocates them)."""
    caches = _caches()
    if kind == "four_layers":
        return caches[:4]
    if kind == "strided":
        return [
            *caches[:2],
            torch.zeros(BLOCKS, HEADS, BLOCK_SIZE, 4 * HEAD_DIM, dtype=torch.uint8)[..., ::2],
            *caches[3:],
        ]
    if kind == "another_shape":
        return [*caches[:4], torch.zeros(BLOCKS + 1, HEADS, BLOCK_SIZE, 2 * HEAD_DIM, dtype=torch.uint8)]
    return caches


def test_the_op_takes_each_layers_cache_in_layer_order_wherever_vllm_put_it(monkeypatch):
    log = []
    monkeypatch.setattr(api, "minimax_m3_dspark_ctx_kv", _Op(log))
    caches = _caches()
    model, _ = _model(log, [caches[1], caches[0], *caches[2:]])
    assert _route()(model, _states(), POSITIONS, SLOTS) is None
    (_, args) = log[-1]
    assert [c.data_ptr() for c in args[5:10]] == [c.data_ptr() for c in (caches[1], caches[0], *caches[2:])]
