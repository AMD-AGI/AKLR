# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1-Flash's step prep on vLLM (CPU), the target's and the DSpark draft's, with stand-ins for vLLM's
code that record what ran.

In the draft's context step the three layers project one MXFP8 copy of ``main_x`` and insert their K/V with an
unfilled query, and the projection's norm writes the speculator's hidden-state rows. Before the replay, the draft's
inputs of its three KV cache groups are one launch at the loop's last call, and the token map with the groups' window
metadata one launch after the last group's build. Before the target's replay, its uploads, its inputs, the token map
with its four groups' window metadata and each compressed slot mapping are one launch each. Each eager launch is
compared with vLLM's launches at its first call of a shape and stays vLLM's where they differ; anything else is
vLLM's, in vLLM's order. Both models' embeddings are one launch from the whole table, which the ranks keep together
or not at all.

The routes keep their checks' verdicts by key for the process: a test's shape or model is its own."""

import logging
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.deepseek_v41 import step_prep
from aklr.plugins.vllm.models.deepseek_v41.step_prep import (
    compressed_slots,
    context_kv,
    embedding,
    head_rows,
    inputs,
    speculators,
    swa_meta,
    target_inputs,
)
from aklr.plugins.vllm.models.deepseek_v41.step_prep import uploads as step_uploads

DSPARK = "vllm.models.deepseek_v41.amd.dspark"
META = "vllm.models.deepseek_v41.amd.ops.swa_decode_meta"
ROUTES = {declared.callee: declared.route for declared in hook.routes()}
PRECOMPUTE = ROUTES[f"{DSPARK}.DSparkDeepseekV4Model.precompute_and_store_context_kv"]
COMBINE = ROUTES[f"{DSPARK}.DSparkDeepseekV4ForCausalLM.combine_hidden_states"]
PREPARE = ROUTES["vllm.v1.worker.gpu.spec_decode.dflash.speculator.prepare_dflash_inputs"]
SET_ATTN = ROUTES["vllm.v1.worker.gpu.spec_decode.dflash.speculator.DFlashSpeculator.set_attn"]
BUILD = ROUTES[f"{META}.build"]
LAUNCH = ROUTES[f"{META}.launch"]
TOKEN_MAP = ROUTES["vllm.v1.attention.ops.metadata.compute_token_to_req_indices"]
RUNNER = "vllm.v1.worker.gpu.model_runner"
UPLOAD = ROUTES[f"{RUNNER}.async_tensor_h2d"]
SLOTS = ROUTES["vllm.models.deepseek_v41.sparse_mla.get_compressed_slot_mapping"]
CAPTURE = ROUTES[f"{RUNNER}.GPUModelRunner.capture_model"]
FINAL_NORM = ROUTES["vllm.model_executor.layers.layernorm.RMSNorm.forward_native"]

HIDDEN, Q_LORA, KV, ROWS, LAYERS = 8, 4, 4, 6, 3
HEADS, HEAD_DIM, PADDED_HEADS, EPS = 2, 4, 16, 1e-6
MAX_REQS, MAX_TOKENS = 4, 64
BF16 = torch.bfloat16
# what the tests made and the routes keep verdicts of, by the object's id: alive for the process
KEPT = []

# vLLM's DSpark draft of DeepSeek-V4.1 (the class the routes take), and another draft
Draft = type("DSparkDeepseekV4ForCausalLM", (), {"__module__": DSPARK})
OtherDraft = type("Qwen3DFlashForCausalLM", (), {"__module__": "vllm.model_executor.models.qwen3_dflash"})


class Speculator(SimpleNamespace):
    """vLLM's DSparkSpeculator as a key: hashed by identity, weakly referenced; what a test leaves out is None, but
    the target's attention groups, which are none, and its 5 drafts a request."""

    __hash__ = object.__hash__
    model = input_buffers = None
    target_attn_groups = ()
    num_speculative_steps = 5


class Builder(SimpleNamespace):
    """vLLM's ROCm SWA metadata builder as a key: hashed by identity, weakly referenced."""

    __hash__ = object.__hash__


class OtherBuilder(SimpleNamespace):
    """Another of vLLM's metadata builders."""

    __hash__ = object.__hash__


def module(name, **attributes):
    made = types.ModuleType(name)
    vars(made).update(attributes)
    return made


@pytest.fixture
def vllm(monkeypatch):
    """vLLM, AITER and the vLLM C ops as the routes reach them, recording: the MXFP8 quantizations (``quantized``),
    the query-and-KV inserts (``inserts``), AITER's rmsnorm writes (``normed``); ``provider`` is the rms_norm
    dispatch's choice, ``takes_qa`` vLLM's say on a linear reading a QuantizedActivation. No graph is being
    captured."""
    state = SimpleNamespace(quantized=[], inserts=[], normed=[], provider="aiter", takes_qa=True)

    def quantize(x):
        state.quantized.append(x)
        return x.clone(), torch.ones(x.shape[0], 1)

    def rmsnorm(out, x, weight, epsilon):
        state.normed.append(out)
        out.copy_(x * weight)

    class DotScaled:
        """vLLM's native ROCm MXFP8 linear kernel."""

    state.DotScaled = DotScaled
    ir = SimpleNamespace(
        ops=SimpleNamespace(
            rms_norm=SimpleNamespace(dispatch=lambda *args: SimpleNamespace(provider=state.provider))
        )
    )
    envs = module("vllm.envs", VLLM_BATCH_INVARIANT=False)
    modules = {
        "vllm": module("vllm", envs=envs, ir=ir),
        "vllm.envs": envs,
        "vllm.model_executor.layers.fusion.quant_activation": module(
            "quant_activation",
            QuantizedActivation=lambda data, scale, orig_dtype, orig_shape, quant_key: SimpleNamespace(
                data=data, scale=scale, orig_dtype=orig_dtype, orig_shape=orig_shape, quant_key=quant_key
            ),
        ),
        "vllm.model_executor.layers.quantization.utils.mxfp8_utils": module(
            "mxfp8", mxfp8_e4m3_quantize=quantize
        ),
        "vllm.model_executor.layers.quantization.utils.quant_utils": module("quant", kMxfp8Dynamic="mxfp8"),
        "vllm.model_executor.kernels.linear.mxfp8.rocm_native": module(
            "rocm_native", RocmDotScaledMxfp8LinearKernel=DotScaled
        ),
        "vllm.models.deepseek_v4.amd.model": module(
            "v4", takes_rocm_mxfp8_input=lambda linear: state.takes_qa
        ),
        "vllm.v1.worker.utils": module(
            "utils", groups_with_metadata_builders=lambda groups: [g for g in groups if g.metadata_builders]
        ),
        "vllm.models.deepseek_v41.amd.rocm": module(
            "rocm", DeepseekV41ROCMAiterSparseSWAMetadataBuilder=Builder
        ),
        "aiter.ops.rmsnorm": module("rmsnorm", rmsnorm=rmsnorm),
    }
    for name, made in modules.items():
        monkeypatch.setitem(sys.modules, name, made)
    ops = SimpleNamespace(
        fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert=lambda *args: state.inserts.append(args)
    )
    monkeypatch.setattr(torch, "ops", SimpleNamespace(_C=ops))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return state


def recorded(spec):
    """``spec`` once vLLM set its attention up."""
    SET_ATTN(spec, *[None] * 6)
    return spec


@pytest.fixture(autouse=True)
def set_attn(monkeypatch):
    monkeypatch.setattr(speculators, "original", lambda route: lambda *args: None)


# ---- the context step: one quantization, the K/V with an unfilled query --------------------------------------


class Linear:
    """A draft layer's fused_wqa_wkv on vLLM's native ROCm kernel, its fp8 weight with 32x32 block scales and
    AITER's preshuffled copy: [q_lora | kv] of its input rows (a QuantizedActivation's are its data), plus ``skew``
    where it is given one; the inputs it was given."""

    def __init__(self, kernel, layer, skew=0):
        self.quant_method = SimpleNamespace(kernel=kernel)
        self.weight = torch.zeros(64, HIDDEN, dtype=torch.uint8)
        self.weight_scale = torch.zeros(2, 1, dtype=torch.uint8)
        self.weight_preshuffled = self.weight
        self.layer, self.skew, self.given = layer, skew, []

    def __call__(self, x):
        self.given.append(x)
        rows = x if torch.is_tensor(x) else x.data + self.skew
        return torch.cat([rows[:, :Q_LORA] * 0, rows[:, :KV] + self.layer], dim=-1), None


def draft_model(vllm, cache_dtype=torch.uint8, skew=0):
    """DSparkDeepseekV4Model's layers as the route reads them."""
    layers = [
        SimpleNamespace(
            attn=SimpleNamespace(
                fused_wqa_wkv=Linear(vllm.DotScaled(), i, skew),
                kv_norm=lambda kv: kv * 3,
                q_lora_rank=Q_LORA,
                n_local_heads=HEADS,
                head_dim=HEAD_DIM,
                padded_heads=PADDED_HEADS,
                eps=EPS,
                swa_cache_layer=SimpleNamespace(
                    kv_cache=torch.zeros(4, 32, 8, dtype=cache_dtype), block_size=32
                ),
                rotary_emb=SimpleNamespace(cos_sin_cache=torch.zeros(16, 4)),
                kv_mxfp8=False,
            )
        )
        for i in range(LAYERS)
    ]
    model = SimpleNamespace(layers=layers)
    KEPT.append(model)
    return model


def context(rows=ROWS):
    main_x = torch.randn(rows, HIDDEN).to(BF16)
    positions = torch.arange(rows) + 100
    slots = [torch.arange(rows) + 32 * i for i in range(LAYERS)]
    return main_x, positions, slots


def test_the_layers_project_one_mxfp8_copy_and_insert_their_kv_with_an_unfilled_query(vllm, monkeypatch):
    model = draft_model(vllm)
    main_x, positions, slots = context()
    assert PRECOMPUTE(model, *context()) is None  # the model's first call: the check
    vllm.quantized.clear(), vllm.inserts.clear()
    for layer in model.layers:
        layer.attn.fused_wqa_wkv.given.clear()

    def filled(*args, **kwargs):
        raise AssertionError("vLLM's zero query is filled; the insert's K/V never reads it")

    with monkeypatch.context() as patched:
        for name in ("zeros", "zeros_like", "full", "full_like"):
            patched.setattr(torch, name, filled)
        assert PRECOMPUTE(model, main_x, positions, slots) is None
    assert len(vllm.quantized) == 1 and torch.equal(vllm.quantized[0], main_x)
    (copy,) = {id(layer.attn.fused_wqa_wkv.given[0]) for layer in model.layers}
    assert not torch.is_tensor(model.layers[0].attn.fused_wqa_wkv.given[0])
    assert model.layers[0].attn.fused_wqa_wkv.given[0].orig_shape == main_x.shape
    assert len(vllm.inserts) == LAYERS
    for i, (layer, insert) in enumerate(zip(model.layers, vllm.inserts, strict=True)):
        query, kv, cache, slot, where, cos_sin, padded_heads, eps, block_size, q_norm, kv_mxfp8 = insert
        assert query.shape == (ROWS, HEADS, HEAD_DIM) and query.dtype == kv.dtype
        assert torch.equal(kv, (main_x[:, :KV] + i) * 3)
        swa = layer.attn.swa_cache_layer.kv_cache
        assert cache.data_ptr() == swa.data_ptr() and cache.shape == (swa.shape[0], swa[0].numel())
        assert slot is slots[i] and where is positions and cos_sin is layer.attn.rotary_emb.cos_sin_cache
        assert (padded_heads, eps, block_size, q_norm, kv_mxfp8) == (PADDED_HEADS, EPS, 32, True, False)


def test_a_layer_without_slots_projects_and_inserts_nothing(vllm):
    model = draft_model(vllm)
    main_x, positions, slots = context()
    assert PRECOMPUTE(model, main_x, positions, None) is None
    assert vllm.inserts == [] and all(len(layer.attn.fused_wqa_wkv.given) == 3 for layer in model.layers)
    assert PRECOMPUTE(model, main_x, positions, [slots[0], None, slots[2]]) is None
    assert [insert[3] for insert in vllm.inserts] == [slots[0], slots[2]]


@pytest.mark.parametrize(
    "unlike",
    [
        pytest.param({"takes_qa": False}, id="vllm-hands-it-no-quantized-input"),
        pytest.param({"weight_preshuffled": None}, id="triton-gemm-quantizing-inside"),
        pytest.param({"weight_scale": torch.zeros(64, 1, dtype=torch.uint8)}, id="per-row-scales"),
        pytest.param({"kernel": object()}, id="another-kernel"),
    ],
)
def test_linears_that_do_not_quantize_then_gemm_take_the_rows(vllm, unlike):
    vllm.takes_qa = unlike.get("takes_qa", True)
    model = draft_model(vllm)
    for layer in model.layers:
        linear = layer.attn.fused_wqa_wkv
        for name in ("weight_preshuffled", "weight_scale"):
            setattr(linear, name, unlike.get(name, getattr(linear, name)))
        linear.quant_method.kernel = unlike.get("kernel", linear.quant_method.kernel)
    main_x, positions, slots = context()
    assert PRECOMPUTE(model, main_x, positions, slots) is None
    assert vllm.quantized == [] and len(vllm.inserts) == LAYERS
    assert all(layer.attn.fused_wqa_wkv.given == [main_x] for layer in model.layers)


def test_a_model_whose_linears_differ_on_the_mxfp8_copy_keeps_the_rows(vllm, caplog):
    model = draft_model(vllm, skew=1)
    main_x, positions, slots = context()
    with caplog.at_level(logging.WARNING):
        assert PRECOMPUTE(model, main_x, positions, slots) is None
    assert "differs from vLLM's" in caplog.text
    for _ in range(2):
        for layer in model.layers:
            assert layer.attn.fused_wqa_wkv.given[-1] is main_x
        assert PRECOMPUTE(model, main_x, positions, slots) is None
    assert len(vllm.quantized) == 1  # the check's


def test_a_capture_before_the_models_first_eager_call_keeps_the_rows(vllm, monkeypatch):
    model = draft_model(vllm)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    main_x, positions, slots = context()
    assert PRECOMPUTE(model, main_x, positions, slots) is None
    assert vllm.quantized == [] and len(vllm.inserts) == LAYERS


def test_other_caches_and_slot_mappings_are_vllms(vllm, monkeypatch):
    main_x, positions, slots = context()
    bf16_cache = draft_model(vllm, cache_dtype=BF16)
    assert PRECOMPUTE(bf16_cache, main_x, positions, slots) is FallbackReason.OUT_OF_CONTRACT
    model = draft_model(vllm)
    assert PRECOMPUTE(model, main_x, positions, slots[0]) is FallbackReason.OUT_OF_CONTRACT
    assert PRECOMPUTE(model, main_x, positions, slots[:2]) is FallbackReason.OUT_OF_CONTRACT
    monkeypatch.setenv("AKLR_DISABLE", context_kv.ROUTE_ID)
    env.reset_cache("AKLR_DISABLE")
    assert PRECOMPUTE(model, main_x, positions, slots) is FallbackReason.DISABLED
    assert vllm.inserts == []


# ---- the context step: the three layers' K/V in one GEMM and one insert ------------------------------------------

V41_Q_LORA, V41_KV, BLOCK, PAD = 1280, 512, 32, 64
# a token's bytes in a block of V4.1's MXFP8 records, of V4's (448 fp8, 64 bf16 and 8 scale bytes)
TOKEN_BYTES = {True: 528, False: 584}


def exact_gemm(rows, weight):
    """A GEMM whose every output element is the same sum wherever its weight row sits (exact in float64 here)."""
    return (rows.double() @ weight.double().T).to(BF16)


class V41Linear(Linear):
    """A draft layer's fused_wqa_wkv of V4.1-Flash's rows (q_lora_rank 1280 and 512 K/V), weights of its own:
    [q_lora | kv] of its input rows, the GEMM of the MXFP8 copy's data where it is given one."""

    def __init__(self, kernel, layer):
        super().__init__(kernel, layer)
        generator = torch.Generator().manual_seed(layer)
        self.weight = torch.randint(
            0, 4, (V41_Q_LORA + V41_KV, HIDDEN), generator=generator, dtype=torch.uint8
        )
        self.weight_scale = torch.zeros((V41_Q_LORA + V41_KV) // 32, 1, dtype=torch.uint8)
        self.weight_preshuffled = self.weight

    def __call__(self, x):
        self.given.append(x)
        return exact_gemm(x if torch.is_tensor(x) else x.data, self.weight), None


class KvNorm:
    """A layer's kv_norm (vLLM's RMSNorm) as the route reads it: its weight times the rows."""

    has_weight, variance_size_override = True, None

    def __init__(self, layer):
        self.weight = torch.full((V41_KV,), 1.0 + layer).to(BF16)
        self.variance_epsilon = 1e-6 * (layer + 1)

    def __call__(self, kv):
        return kv * self.weight


class DraftModel(SimpleNamespace):
    """DSparkDeepseekV4Model as a key: hashed by identity, weakly referenced."""

    __hash__ = object.__hash__


@pytest.fixture
def layers(monkeypatch, vllm):
    """V4.1-Flash's draft layers on gfx950, AITER's GEMM of 32x32 block scales (``gemms``: what it was given, the
    weight's rows) and the launch of the layers' inserts (``launches``), which writes ``skew`` into its first cache
    where it is not 0."""
    state = SimpleNamespace(gemms=[], launches=[], skew=0, gemm_skew=0, arch="gfx950:sramecc+:xnack-")

    def gemm(x, x_scale, weight, weight_scale, out_dtype, preshuffled):
        state.gemms.append((weight.shape, weight_scale.shape, out_dtype, preshuffled is weight))
        return exact_gemm(x, weight) + state.gemm_skew

    def launch(kv, weights, eps, positions, cos_sin, caches, slots, block_size, mxfp8):
        state.launches.append(
            SimpleNamespace(
                kv=kv.clone(),
                weights=weights,
                eps=eps,
                positions=positions,
                cos_sin=cos_sin,
                caches=caches,
                slots=slots,
                block_size=block_size,
                mxfp8=mxfp8,
            )
        )
        if state.skew:
            caches[0].view(-1)[0] = state.skew

    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.kernels.linear.mxfp8.rocm_block32_gemm",
        module("rocm_block32_gemm", rocm_mxfp8_block32_gemm=gemm),
    )
    kernels = module("kernels", context_kv=launch)
    monkeypatch.setitem(sys.modules, f"{step_prep.__name__}.kernels", kernels)
    monkeypatch.setattr(step_prep, "kernels", kernels, raising=False)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: SimpleNamespace(gcnArchName=state.arch)
    )
    state.vllm = vllm
    return state


def v41_draft(layers, tables=1, mxfp8=True):
    """DSparkDeepseekV4Model's three layers of V4.1-Flash as the route reads them: uint8 fp8_ds_mla caches of 32-token
    blocks, V4.1's MXFP8 records (``mxfp8``) or V4's, one rotation table (or one each for ``tables`` 3)."""
    shared = torch.zeros(16, 64)
    model = DraftModel(
        layers=[
            SimpleNamespace(
                attn=SimpleNamespace(
                    fused_wqa_wkv=V41Linear(layers.vllm.DotScaled(), i),
                    kv_norm=KvNorm(i),
                    q_lora_rank=V41_Q_LORA,
                    n_local_heads=HEADS,
                    head_dim=V41_KV,
                    padded_heads=PADDED_HEADS,
                    eps=EPS,
                    # blocks padded to a whole number of the compressed caches' records too, as vLLM pads them
                    swa_cache_layer=SimpleNamespace(
                        kv_cache=torch.zeros(4, BLOCK * TOKEN_BYTES[mxfp8] + PAD, dtype=torch.uint8)[
                            :, : BLOCK * TOKEN_BYTES[mxfp8]
                        ].view(4, BLOCK, TOKEN_BYTES[mxfp8]),
                        block_size=BLOCK,
                    ),
                    rotary_emb=SimpleNamespace(cos_sin_cache=shared if tables == 1 else torch.zeros(16, 64)),
                    kv_mxfp8=mxfp8,
                )
            )
            for i in range(LAYERS)
        ]
    )
    KEPT.append(model)
    return model


@pytest.mark.parametrize("mxfp8", [True, False], ids=["v41-mxfp8-records", "v4-records"])
def test_the_layers_kv_is_one_gemm_of_their_kv_rows_and_one_insert(layers, mxfp8):
    model = v41_draft(layers, mxfp8=mxfp8)
    main_x, positions, slots = context()
    assert PRECOMPUTE(model, *context()) is None  # the row count's first call: the checks
    layers.gemms.clear(), layers.launches.clear(), layers.vllm.inserts.clear(), layers.vllm.quantized.clear()
    for layer in model.layers:
        layer.attn.fused_wqa_wkv.given.clear()
    assert PRECOMPUTE(model, main_x, positions, slots) is None
    assert layers.vllm.inserts == [] and all(layer.attn.fused_wqa_wkv.given == [] for layer in model.layers)
    assert len(layers.vllm.quantized) == 1 and torch.equal(layers.vllm.quantized[0], main_x)
    # vLLM's GEMM of a layer's whole rows, so the same M, N and K: the same kernel
    first = model.layers[0].attn.fused_wqa_wkv
    assert layers.gemms == [(first.weight.shape, first.weight_scale.shape, BF16, True)]
    (launch,) = layers.launches
    for i, layer in enumerate(model.layers):
        attn = layer.attn
        theirs = exact_gemm(main_x, attn.fused_wqa_wkv.weight)[:, V41_Q_LORA:]
        assert torch.equal(launch.kv[:, i * V41_KV : (i + 1) * V41_KV], theirs)
        assert torch.equal(launch.weights[i], attn.kv_norm.weight)
        assert launch.eps[i].item() == attn.kv_norm.variance_epsilon and launch.eps.dtype == torch.float64
        cache = attn.swa_cache_layer.kv_cache
        assert launch.caches[i].data_ptr() == cache.data_ptr()
        assert launch.caches[i].shape == (4, BLOCK * TOKEN_BYTES[mxfp8])
        assert launch.caches[i].stride() == (BLOCK * TOKEN_BYTES[mxfp8] + PAD, 1)
        assert launch.slots[i] is slots[i]
    assert launch.positions is positions and launch.cos_sin is model.layers[0].attn.rotary_emb.cos_sin_cache
    assert launch.block_size == BLOCK and launch.mxfp8 is mxfp8


def test_the_layers_one_gemm_and_insert_are_checked_once_a_row_bucket(layers):
    model = v41_draft(layers)
    assert PRECOMPUTE(model, *context()) is None  # 6 rows: the bucket's first call, the checks
    layers.gemms.clear(), layers.launches.clear(), layers.vllm.inserts.clear()
    for layer in model.layers:
        layer.attn.fused_wqa_wkv.given.clear()
    assert PRECOMPUTE(model, *context(rows=5)) is None  # 5 rows, the same bit length: no check
    assert len(layers.gemms) == 1 and len(layers.launches) == 1 and layers.vllm.inserts == []
    assert all(layer.attn.fused_wqa_wkv.given == [] for layer in model.layers)


def test_layers_whose_one_gemm_or_insert_differs_from_vllms_are_vllms_loop(layers, caplog):
    for skew in ("gemm_skew", "skew"):
        setattr(layers, skew, 1)
        model = v41_draft(layers)
        main_x, positions, slots = context()
        with caplog.at_level(logging.WARNING):
            assert PRECOMPUTE(model, main_x, positions, slots) is None
        assert "draft layers' K/V in one GEMM and one insert differs from vLLM's" in caplog.text
        layers.launches.clear(), layers.vllm.inserts.clear()
        assert PRECOMPUTE(model, main_x, positions, slots) is None
        assert layers.launches == [] and [insert[3] for insert in layers.vllm.inserts] == slots
        setattr(layers, skew, 0)
        caplog.clear()


@pytest.mark.parametrize(
    "unlike",
    [
        "a-layer-without-slots",
        "another-device",
        "another-norm",
        "a-table-each",
        "the-route-off",
        "int32-slots",
        "a-layout-each",
    ],
)
def test_layers_not_inserting_alike_or_with_the_route_off_are_vllms_loop(layers, monkeypatch, unlike):
    model = v41_draft(layers, tables=3 if unlike == "a-table-each" else 1)
    if unlike == "a-layout-each":
        model.layers[1].attn.kv_mxfp8 = False
    main_x, positions, slots = context()
    if unlike == "a-layer-without-slots":
        slots[1] = None
    if unlike == "int32-slots":
        slots = [slot.to(torch.int32) for slot in slots]
    layers.arch = "gfx942:sramecc+:xnack-" if unlike == "another-device" else layers.arch
    layers.vllm.provider = "native" if unlike == "another-norm" else "aiter"
    if unlike == "the-route-off":
        monkeypatch.setenv("AKLR_DISABLE", context_kv.LAYERS_ROUTE_ID)
        env.reset_cache("AKLR_DISABLE")
    for _ in range(2):
        layers.vllm.inserts.clear()
        assert PRECOMPUTE(model, main_x, positions, slots) is None
        assert layers.launches == [] and layers.gemms == []
        assert [insert[3] for insert in layers.vllm.inserts] == [slot for slot in slots if slot is not None]


# ---- the context step: the norm into the hidden-state rows --------------------------------------------------


class Norm:
    """main_norm (vLLM's RMSNorm) as the route reads it: its weight times the rows, ``off`` added."""

    has_weight, variance_size_override, variance_epsilon = True, None, 1e-6

    def __init__(self, off=0):
        self.weight = SimpleNamespace(data=torch.full((HIDDEN,), 2.0).to(BF16))
        self.off, self.calls = off, 0

    def __call__(self, x):
        self.calls += 1
        return x * self.weight.data + self.off


def combining(vllm, off=0):
    """A DSpark speculator, recorded, whose draft combines the staged rows: main_proj takes the first HIDDEN
    columns plus 1, main_norm is ``Norm(off)``."""
    model = Draft()
    model.model = SimpleNamespace(main_proj=lambda aux: aux[:, :HIDDEN] + 1, main_norm=Norm(off))
    KEPT.append(model)
    staging = torch.randn(MAX_TOKENS, 3 * HIDDEN).to(BF16)
    hidden_states = torch.zeros(MAX_TOKENS, HIDDEN, dtype=BF16)
    return recorded(Speculator(model=model, _aux_staging=staging, hidden_states=hidden_states)), staging


def test_the_staged_rows_norm_into_the_speculators_hidden_states(vllm):
    spec, staging = combining(vllm)
    out = COMBINE(spec.model, staging[:ROWS])
    assert out.data_ptr() == spec.hidden_states.data_ptr() and out.shape == (ROWS, HIDDEN)
    assert torch.equal(spec.hidden_states[:ROWS], (staging[:ROWS, :HIDDEN] + 1) * 2)
    assert vllm.normed[-1] is out
    norm = spec.model.model.main_norm
    assert norm.calls == 1  # the check of the rows' count, on random rows
    COMBINE(spec.model, staging[:ROWS])
    assert norm.calls == 1


def test_rows_the_dispatch_gives_another_norm_or_whose_norm_differs_keep_vllms_norm(vllm):
    spec, staging = combining(vllm, off=1)
    out = COMBINE(spec.model, staging[:ROWS])
    assert torch.equal(out, (staging[:ROWS, :HIDDEN] + 1) * 2 + 1)
    assert not spec.hidden_states.any()
    vllm.normed.clear()
    vllm.provider = "native"
    spec, staging = combining(vllm)
    COMBINE(spec.model, staging[:ROWS])
    assert vllm.normed == [] and not spec.hidden_states.any()


def test_rows_not_staged_and_other_drafts_are_vllms(vllm):
    spec, staging = combining(vllm)
    assert COMBINE(spec.model, staging[:ROWS].clone()) is FallbackReason.OUT_OF_CONTRACT
    assert COMBINE(spec.model, staging[1 : ROWS + 1]) is FallbackReason.OUT_OF_CONTRACT
    other = OtherDraft()
    recorded(Speculator(model=other, _aux_staging=staging, hidden_states=torch.zeros(MAX_TOKENS, HIDDEN)))
    assert COMBINE(other, staging[:ROWS]) is FallbackReason.OUT_OF_CONTRACT


# ---- the draft's inputs of its groups ------------------------------------------------------------------------


@pytest.fixture
def prepare(monkeypatch, vllm):
    """vLLM's prepare_dflash_inputs and the one launch of the groups, recording (``runs``): each writes a group's
    block size into its query slot mapping, its block stride into its context slot mapping and 7 into the input
    ids; ``skew`` is added to what the launch writes."""
    state = SimpleNamespace(runs=[], skew=0)

    def writes(call, skew=0):
        call[1].fill_(call[17] + skew)
        call[3].fill_(call[18])
        call[0].input_ids.fill_(7)

    def vllms(*call):
        state.runs.append(("vllm", call[17]))
        writes(call)

    def launch(calls, num_reqs, num_blocks):
        state.runs.append(("launch", [call[17] for call in calls], num_reqs, num_blocks))
        for call in calls:
            writes(call, state.skew)

    monkeypatch.setattr(inputs, "original", lambda route: vllms)
    kernels = module("kernels", PREPARE_BLOCK=128, prepare_inputs=launch)
    monkeypatch.setitem(sys.modules, f"{step_prep.__name__}.kernels", kernels)
    monkeypatch.setattr(step_prep, "kernels", kernels, raising=False)
    return state


def drafting(model=None, groups=3):
    """A DSpark speculator, recorded, of ``groups`` draft KV cache groups (KV cache groups 1, 2, ...)."""
    names = ("input_ids", "positions", "is_padding", "query_start_loc", "seq_lens")
    context_rows = torch.zeros(groups, MAX_TOKENS, dtype=torch.int64)
    return recorded(
        Speculator(
            model=Draft() if model is None else model,
            input_buffers=SimpleNamespace(
                **{name: torch.zeros(MAX_TOKENS, dtype=torch.int32) for name in names}
            ),
            draft_kv_cache_group_ids=list(range(1, groups + 1)),
            _context_slot_mappings=context_rows,
            context_rows=context_rows,
            slot_mappings=torch.zeros(groups + 1, MAX_TOKENS, dtype=torch.int64),
        )
    )


def test_the_loops_calls_run_as_one_launch_at_its_last_group(prepare):
    spec = drafting()
    calls = loop_of(spec, layout=1)
    for call in calls:
        assert PREPARE(*call) is None  # the shape's first: the check
    prepare.runs.clear()
    for call in calls[:-1]:
        assert PREPARE(*call) is None
        assert prepare.runs == []
    assert PREPARE(*calls[-1]) is None
    assert prepare.runs == [("launch", [32, 64, 96], 2, 1)]
    assert [int(call[1][0]) for call in calls] == [32, 64, 96]


def test_inputs_of_a_shape_whose_launch_differs_from_vllms_are_vllms(prepare, caplog):
    prepare.skew = 1
    spec = drafting()
    calls = loop_of(spec, layout=2)
    with caplog.at_level(logging.WARNING):
        for call in calls:
            assert PREPARE(*call) is None
    assert "differs from vLLM's" in caplog.text
    assert [int(call[1][0]) for call in calls] == [32, 64, 96]  # vLLM's, the check's fills undone
    prepare.runs.clear()
    for call in calls:
        assert PREPARE(*call) is None
    assert prepare.runs == [("vllm", 32), ("vllm", 64), ("vllm", 96)]


def test_a_call_out_of_the_loops_order_runs_the_held_ones_first(prepare):
    spec = drafting()
    calls = loop_of(spec, layout=3)
    for call in calls:
        PREPARE(*call)
    prepare.runs.clear()
    assert PREPARE(*calls[0]) is None and PREPARE(*calls[1]) is None
    assert PREPARE(*calls[0]) is None  # a new loop: the held ones are vLLM's
    assert prepare.runs == [("vllm", 32), ("vllm", 64)]
    assert PREPARE(*calls[2]) is FallbackReason.OUT_OF_CONTRACT
    assert prepare.runs == [("vllm", 32), ("vllm", 64), ("vllm", 32)]


def test_a_loop_whose_calls_differ_in_more_than_the_groups_arguments_is_vllms(prepare):
    spec = drafting()
    calls = loop_of(spec, layout=4)
    calls[1] = calls[1][:23] + (7,) + calls[1][24:]  # another query width
    for call in calls:
        assert PREPARE(*call) is None
    assert prepare.runs == [("vllm", 32), ("vllm", 64), ("vllm", 96)]


def test_other_speculators_and_single_groups_are_vllms(prepare, monkeypatch):
    other = drafting(model=OtherDraft())
    single = drafting(groups=1)
    for spec in (other, single):
        for call in loop_of(spec, layout=5):
            assert PREPARE(*call) is FallbackReason.OUT_OF_CONTRACT
    monkeypatch.setenv("AKLR_DISABLE", inputs.ROUTE_ID)
    env.reset_cache("AKLR_DISABLE")
    assert PREPARE(*loop_of(drafting(), layout=6)[0]) is FallbackReason.DISABLED
    assert prepare.runs == []


def loop_of(spec, layout):
    """propose's calls of prepare_dflash_inputs for ``spec``, one a group: two requests of 6 tokens; ``layout`` is
    the context-parallel interleave (a shape of its own)."""
    batch = SimpleNamespace(num_reqs=2, num_scheduled_tokens=torch.tensor([6, 6, 0]))
    shared = [torch.zeros(MAX_TOKENS, dtype=torch.int64) for _ in range(6)]
    target = tuple(torch.zeros(4) for _ in range(6))
    return [
        (
            spec.input_buffers,
            spec.slot_mappings[gid],
            shared[0],
            spec.context_rows[i],
            *shared[1:],
            batch,
            *target,
        )
        + (torch.zeros(MAX_REQS, 8, dtype=torch.int32), 32 * (i + 1), 64 * (i + 1), 0, 1, layout, 99, 6, 5)
        + (MAX_REQS, MAX_TOKENS, 4096, False, None)
        for i, gid in enumerate(spec.draft_kv_cache_group_ids)
    ]


# ---- the token map and the groups' window metadata -----------------------------------------------------------


def hooked(route, own):
    """``route`` installed in front of vLLM's ``own``: vLLM's runs where the route falls back."""

    def call(*args, **kwargs):
        result = route(*args, **kwargs)
        return own(*args, **kwargs) if isinstance(result, FallbackReason) else result

    return call


@pytest.fixture
def meta(monkeypatch, vllm):
    """vLLM's swa_decode_meta.build of a builder (``build``, the route in front), which maps the tokens once a
    batch and launches the group's window metadata through the routes in front of vLLM's kernels, for a batch of up
    to its MAX_ROWS rows; what the rest of vLLM's build writes for a batch it does not take; and the one launch of
    the groups. Each records (``runs``) and writes: the map 1s, a group's launch its block size into its lens and the
    ragged rows (one entry a row, ``rows`` its end), the rest of the build the same and garbage after the end;
    ``skew`` is added to what the one launch writes into the lens, ``ragged_skew`` into the ragged rows. A builder
    that is not ``fused`` leaves the batch to the rest of vLLM's build."""
    state = SimpleNamespace(runs=[], skew=0, ragged_skew=0, max_rows=[])
    swa_decode_meta = module(META, MAX_ROWS=32)
    monkeypatch.setitem(sys.modules, META, swa_decode_meta)

    def vllms_map(query_start_loc, out, num_mapped, num_tokens):
        state.runs.append("map")
        out[:num_tokens].fill_(1)
        return out[:num_tokens]

    def writes(args, skew=0, ragged_skew=0):
        rows = args[11]
        args[3].fill_(args[13] + skew)
        args[4][:rows] = args[13] + ragged_skew
        args[5][: rows + 1] = torch.arange(rows + 1)

    def vllms_launch(*args):
        state.runs.append(("launch", args[13]))
        writes(args)

    def unfused(args):
        state.runs.append(("unfused", args[13]))
        writes(args)
        args[4][args[11] :] = torch.randint(-9, 9, args[4][args[11] :].shape)

    def vllms_build(builder, common_prefix_len, cam, fast_build, replay_start, metadata_cls):
        state.max_rows.append(swa_decode_meta.MAX_ROWS)
        if not builder.fused or cam.rows > swa_decode_meta.MAX_ROWS:
            return None
        if cam.state.map is None:
            cam.state.map = hooked(TOKEN_MAP, vllms_map)(cam.query_start_loc, builder.map, cam.rows, cam.rows)
        hooked(LAUNCH, vllms_launch)(
            cam.slot_mapping,
            builder.is_valid[: cam.rows],
            builder.indices,
            builder.lens,
            builder.ragged,
            builder.indptr,
            cam.query_start_loc,
            cam.seq_lens,
            cam.state.map,
            cam.block_table,
            builder.no_replay_start,
            cam.rows,
            128,
            builder.block_size,
            not cam.causal,
        )
        return SimpleNamespace(built=builder)

    def launch(token, launches):
        state.runs.append(("one launch", len(launches)))
        token[1][: token[3]].fill_(1)
        for args in launches:
            writes(args, state.skew, state.ragged_skew)

    originals = {BUILD: vllms_build, TOKEN_MAP: vllms_map, LAUNCH: vllms_launch}
    monkeypatch.setattr(swa_meta, "original", lambda route: originals[route])
    kernels = module("kernels", swa_meta=launch, unfused_swa_meta=unfused)
    monkeypatch.setitem(sys.modules, f"{step_prep.__name__}.kernels", kernels)
    monkeypatch.setattr(step_prep, "kernels", kernels, raising=False)
    state.build = hooked(BUILD, vllms_build)
    state.swa_decode_meta = swa_decode_meta
    return state


def swa_builders(width, groups):
    """``groups`` SWA metadata builders whose index rows are ``width`` wide (a shape of their own) and whose block
    sizes are 16, 32, ...; kept."""
    made = [
        Builder(
            fused=True,
            block_size=16 * (i + 1),
            map=torch.zeros(MAX_TOKENS, dtype=torch.int32),
            is_valid=torch.zeros(MAX_TOKENS, dtype=torch.bool),
            indices=torch.zeros(MAX_TOKENS, 1, width, dtype=torch.int32),
            lens=torch.zeros(MAX_TOKENS, dtype=torch.int32),
            ragged=torch.zeros(MAX_TOKENS * width, dtype=torch.int32),
            indptr=torch.zeros(MAX_TOKENS + 1, dtype=torch.int32),
            no_replay_start=torch.zeros(MAX_REQS, dtype=torch.int32),
        )
        for i in range(groups)
    ]
    KEPT.extend(made)
    return made


def attn_groups_of(builders):
    """vLLM's attention groups of KV cache groups each built by one of ``builders`` (a group without builders where
    one is None)."""
    return [
        []
        if builder is None
        else [
            SimpleNamespace(metadata_builders=[builder], get_metadata_builder=lambda builder=builder: builder)
        ]
        for builder in builders
    ]


def builders_of(width, groups=3, model=None):
    """A DSpark speculator, recorded and kept, of ``groups`` draft groups (KV cache groups 1, 2, ...) of SWA
    builders (``swa_builders``); its builders."""
    made = swa_builders(width, groups)
    spec = Speculator(
        model=Draft() if model is None else model,
        draft_kv_cache_group_ids=list(range(1, groups + 1)),
        attn_groups=attn_groups_of([None, *made]),
    )
    KEPT.append(recorded(spec))
    return made


def target_builders_of(width, groups=4, between=False):
    """A DSpark speculator, recorded and kept, whose target has ``groups`` SWA groups of their own builders
    (``swa_builders``) and then a group another builder builds, which comes between the first two SWA groups where
    ``between``; the SWA builders."""
    made = swa_builders(width, groups)
    other = OtherBuilder()
    order = [made[0], other, *made[1:]] if between else [*made, other]
    spec = Speculator(
        model=Draft(), draft_kv_cache_group_ids=[], attn_groups=[], target_attn_groups=attn_groups_of(order)
    )
    KEPT.extend([recorded(spec), other])
    return made


def step(meta, builders, causal=False, rows=ROWS):
    """build_attn_metadata's builds of one batch of ``rows`` tokens, the first group's map the later groups': each
    builder's metadata, after the rest of vLLM's build (recorded) where swa_decode_meta's build returns None."""
    state = SimpleNamespace(map=None)
    query_start_loc = torch.tensor([0, rows], dtype=torch.int32)
    seq_lens = torch.tensor([100], dtype=torch.int32)
    built = []
    for builder in builders:
        cam = SimpleNamespace(
            causal=causal,
            rows=rows,
            state=state,
            query_start_loc=query_start_loc,
            seq_lens=seq_lens,
            slot_mapping=torch.arange(rows),
            block_table=torch.zeros(1, 8, dtype=torch.int32),
        )
        built.append(meta.build(builder, 0, cam, False, None, object))
        if built[-1] is None:
            meta.runs.append(("rest", builder.block_size))
    return built


def stepped_twice(meta, builders, **batch):
    """The runs of a batch's second step (its first is the shape's check), the lens of every builder cleared
    before it; the step's metadata."""
    step(meta, builders, **batch)
    meta.runs.clear()
    for builder in builders:
        builder.lens.zero_()
    return step(meta, builders, **batch)


def test_the_groups_map_and_window_metadata_run_as_one_launch_after_the_last_build(meta):
    builders = builders_of(width=40)
    built = stepped_twice(meta, builders)
    assert meta.runs == [("one launch", 3)]
    assert [out.built for out in built] == builders
    assert [int(builder.lens[0]) for builder in builders] == [16, 32, 48]
    assert builders[0].map[:ROWS].eq(1).all()


def test_the_targets_causal_groups_run_as_one_launch_after_their_last_build(meta):
    builders = target_builders_of(width=50)
    built = stepped_twice(meta, builders, causal=True)
    assert meta.runs == [("one launch", 4)]
    assert [out.built for out in built] == builders
    assert [int(builder.lens[0]) for builder in builders] == [16, 32, 48, 64]


def test_a_build_that_takes_the_rest_of_vllms_runs_the_held_calls_first(meta):
    builders = builders_of(width=41)
    step(meta, builders)
    meta.runs.clear()
    builders[1].fused = False
    built = step(meta, builders)
    assert meta.runs == ["map", ("launch", 16), ("rest", 32), ("launch", 48)]
    assert built[1] is None and built[2].built is builders[2]


def test_metadata_of_a_shape_whose_launch_differs_from_vllms_is_vllms(meta, caplog):
    meta.skew = 1
    builders = builders_of(width=42)
    with caplog.at_level(logging.WARNING):
        step(meta, builders)
    assert "differs from vLLM's" in caplog.text
    assert [int(builder.lens[0]) for builder in builders] == [16, 32, 48]
    meta.runs.clear()
    step(meta, builders)
    assert meta.runs == ["map", ("launch", 16), ("launch", 32), ("launch", 48)]


def test_a_batch_over_vllms_rows_runs_as_one_launch_compared_up_to_the_ragged_rows_ends(meta):
    for builders, causal in ((builders_of(width=51), False), (target_builders_of(width=51), True)):
        built = stepped_twice(meta, builders, causal=causal, rows=40)
        assert meta.runs == [("one launch", len(builders))]
        assert [out.built for out in built] == builders
        assert set(meta.max_rows) == {swa_meta.ROWS}
        assert meta.swa_decode_meta.MAX_ROWS == 32


def test_a_batch_over_vllms_rows_whose_launch_differs_from_the_rest_of_vllms_build_is_that(meta, caplog):
    meta.ragged_skew = 1
    builders = builders_of(width=52)
    with caplog.at_level(logging.WARNING):
        step(meta, builders, rows=40)
    assert "differs from vLLM's" in caplog.text
    meta.runs.clear()
    step(meta, builders, rows=40)
    assert meta.runs == ["map", ("unfused", 16), ("unfused", 32), ("unfused", 48)]
    assert [int(builder.ragged[0]) for builder in builders] == [16, 32, 48]


def test_held_calls_of_a_batch_over_vllms_rows_run_as_the_rest_of_vllms_build(meta):
    builders = builders_of(width=53)
    step(meta, builders, rows=40)
    meta.runs.clear()
    builders[1].fused = False
    step(meta, builders, rows=40)
    assert meta.runs == ["map", ("unfused", 16), ("rest", 32), ("rest", 48)]


def test_batches_over_the_routes_rows_or_with_their_route_off_are_vllms(meta, monkeypatch):
    rest = [("rest", 16), ("rest", 32), ("rest", 48)]
    step(meta, builders_of(width=54), rows=swa_meta.ROWS + 1)
    assert meta.runs == rest
    monkeypatch.setenv("AKLR_DISABLE", swa_meta.ROWS_ROUTE_ID)
    env.reset_cache("AKLR_DISABLE")
    meta.runs.clear()
    meta.max_rows.clear()
    step(meta, builders_of(width=55), rows=40)
    assert meta.runs == rest
    assert set(meta.max_rows) == {32}


def test_causal_builds_captures_and_other_drafts_are_vllms(meta, monkeypatch):
    vllms = ["map", ("launch", 16), ("launch", 32), ("launch", 48)]
    for builds in (
        lambda: step(meta, builders_of(width=43), causal=True),
        lambda: step(meta, builders_of(width=43, model=OtherDraft())),
    ):
        meta.runs.clear()
        builds()
        assert meta.runs == vllms
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    meta.runs.clear()
    step(meta, builders_of(width=44))
    assert meta.runs == vllms
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setenv("AKLR_DISABLE", swa_meta.ROUTE_ID)
    env.reset_cache("AKLR_DISABLE")
    meta.runs.clear()
    step(meta, builders_of(width=45))
    assert meta.runs == vllms


def test_target_groups_another_build_comes_between_noncausal_or_off_are_vllms(meta, monkeypatch):
    vllms = ["map", ("launch", 16), ("launch", 32), ("launch", 48), ("launch", 64)]
    for builds in (
        lambda: step(meta, target_builders_of(width=56, between=True), causal=True),
        lambda: step(meta, target_builders_of(width=56)),
    ):
        meta.runs.clear()
        builds()
        assert meta.runs == vllms
    monkeypatch.setenv("AKLR_DISABLE", swa_meta.TARGET_ROUTE_ID)
    env.reset_cache("AKLR_DISABLE")
    meta.runs.clear()
    step(meta, target_builders_of(width=57), causal=True)
    assert meta.runs == vllms
    meta.runs.clear()
    stepped_twice(meta, builders_of(width=57))
    assert meta.runs == [("one launch", 3)]


# ---- the target's uploads -------------------------------------------------------------------------------------


@pytest.fixture
def uploads(monkeypatch, vllm):
    """vLLM's async_tensor_h2d (``upload``, the route in front), its pool of host buffers the device reads, and the
    one launch of the uploads, each recording (``runs``): vLLM's copies an array into its tensor (a new one of the
    dtype, the array's by default, or ``out``), the launch each entry's words from the pool's buffer, plus ``skew``.
    A DeepSeek-V4.1 DSpark speculator is recorded."""
    state = SimpleNamespace(runs=[], skew=0)

    def vllms(data, device=None, dtype=None, out=None):
        state.runs.append(("copy", len(data)))
        staged = torch.as_tensor(data, dtype=dtype if out is None else out.dtype)
        return staged.clone() if out is None else out.copy_(staged)

    class UvaBufferPool:
        def __init__(self, size, dtype):
            self.dtype = dtype

        def copy_to_uva(self, x):
            return torch.as_tensor(x, dtype=self.dtype).clone()

    def launch(host, entries):
        state.runs.append(("one launch", len(entries)))
        for offset, dst, n in entries:
            dst.copy_(host[offset : offset + n] + state.skew)

    monkeypatch.setitem(
        sys.modules, "vllm.v1.worker.gpu.buffer_utils", module("buffers", UvaBufferPool=UvaBufferPool)
    )
    monkeypatch.setattr(step_uploads, "original", lambda route: vllms)
    kernels = module("kernels", uploads=launch)
    monkeypatch.setitem(sys.modules, f"{step_prep.__name__}.kernels", kernels)
    monkeypatch.setattr(step_prep, "kernels", kernels, raising=False)
    state.upload = hooked(UPLOAD, vllms)
    state.spec = recorded(Speculator(model=Draft()))
    return state


def uploaded(uploads, reqs=2, drafts=True):
    """prepare_inputs' uploads of a batch of ``reqs`` requests of 6 tokens each (the logits' offsets when
    ``drafts``), the query offsets into a buffer of 5: the tensors they land in."""
    idx_mapping = np.arange(reqs, dtype=np.int32)[::-1].copy()
    rows = [uploads.upload(idx_mapping, device="cpu", dtype=torch.int64)]
    if drafts:
        rows.append(uploads.upload(np.arange(reqs + 1, dtype=np.int32) * 6, device="cpu"))
    query_start_loc = np.full(5, 6 * reqs, dtype=np.int32)
    query_start_loc[: reqs + 1] = np.arange(reqs + 1) * 6
    rows.append(uploads.upload(query_start_loc, out=torch.zeros(5, dtype=torch.int32)))
    return rows


def test_the_steps_uploads_are_one_launch_at_the_upload_into_the_buffer(uploads):
    for drafts in (True, False):
        uploaded(uploads, drafts=drafts)  # the set's first: the check
        uploads.runs.clear()
        rows = uploaded(uploads, drafts=drafts)
        assert uploads.runs == [("one launch", 3 if drafts else 2)]
        assert rows[0].dtype == torch.int64 and rows[0].tolist() == [1, 0]
        assert rows[-1].tolist() == [0, 6, 12, 12, 12]
        if drafts:
            assert rows[1].dtype == torch.int32 and rows[1].tolist() == [0, 6, 12]


def test_uploads_whose_launch_differs_from_vllms_copies_are_vllms(uploads, caplog):
    uploads.skew = 1
    with caplog.at_level(logging.WARNING):
        rows = uploaded(uploads, reqs=3)
    assert "differs from vLLM's" in caplog.text
    assert rows[0].tolist() == [2, 1, 0]
    uploads.runs.clear()
    uploaded(uploads, reqs=3)
    assert uploads.runs == [("copy", 3), ("copy", 4), ("copy", 5)]


def test_another_upload_copies_the_held_ones_first(uploads):
    for other in (
        lambda: uploads.upload([1, 2], device="cpu"),
        lambda: uploads.upload(np.zeros((2, 2), dtype=np.int32), device="cpu"),
        lambda: uploads.upload(np.zeros(2, dtype=np.float32), device="cpu"),
        lambda: uploads.upload(np.zeros(3, dtype=np.int32), out=torch.zeros(6, dtype=torch.int32)[::2]),
    ):
        uploads.runs.clear()
        rows = [uploads.upload(np.array([4], dtype=np.int32), device="cpu", dtype=torch.int64)]
        other()
        assert uploads.runs[0] == ("copy", 1) and len(uploads.runs) == 2
        assert rows[0].tolist() == [4]
    uploads.runs.clear()
    for _ in range(3):
        uploads.upload(np.array([4], dtype=np.int32), device="cpu", dtype=torch.int64)
    assert uploads.runs == [("copy", 1), ("copy", 1), ("copy", 1)]


def test_uploads_inside_a_capture_or_with_the_route_off_are_vllms(uploads, monkeypatch):
    vllms = [("copy", 2), ("copy", 3), ("copy", 5)]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    uploaded(uploads)
    assert uploads.runs == vllms
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setenv("AKLR_DISABLE", step_uploads.ROUTE_ID)
    env.reset_cache("AKLR_DISABLE")
    uploads.runs.clear()
    uploaded(uploads)
    assert uploads.runs == vllms


# ---- the target's inputs --------------------------------------------------------------------------------------


@pytest.fixture
def target(monkeypatch, vllm):
    """vLLM's expand_idx_mapping, prepare_pos_seq_lens, prepare_prefill_inputs and combine_sampled_and_draft_tokens
    (each the route in front, in ``calls``) and the one launch of the three, each recording (``runs``) and writing:
    the rows 7s and the positions in a request 0, 1, ...; the positions 3s and the sequence lengths 9s; the input ids
    5s and the logits' indices 0, 1, ...; ``skew`` is added to what the launch writes into the sequence lengths. A
    DeepSeek-V4.1 DSpark speculator is recorded."""
    state = SimpleNamespace(runs=[], skew=0)

    def expand(idx_mapping, total, cu_num_logits, max_expand_len):
        state.runs.append("expand")
        return torch.full((total,), 7, dtype=torch.int64), torch.arange(total, dtype=torch.int32)

    def positions(idx_mapping, query_start_loc, num_computed_tokens, pos, seq_lens, skew=0):
        state.runs.append("positions")
        pos.fill_(3)
        seq_lens.fill_(9 + skew)

    def prefill(*args):
        state.runs.append("prefill")

    def combine(
        input_ids, idx_mapping, last, query_start_loc, seq_lens, prefill_len, drafts, cu, num_logits, new=1
    ):
        state.runs.append("combine")
        input_ids.fill_(5)
        return torch.arange(num_logits, dtype=torch.int64)

    def launch(expanded, positions_args, combine_args, logits_indices):
        state.runs.append(("one launch", expanded is not None))
        if expanded is not None:
            expanded[4].fill_(7)
            expanded[5].copy_(torch.arange(expanded[1], dtype=torch.int32))
        positions_args[3].fill_(3)
        positions_args[4].fill_(9 + state.skew)
        combine_args[0].fill_(5)
        logits_indices.copy_(torch.arange(combine_args[8]))

    own = {"expand_idx_mapping": expand, "prepare_pos_seq_lens": positions, "prepare_prefill_inputs": prefill}
    own["combine_sampled_and_draft_tokens"] = combine
    routes = {ROUTES[f"{RUNNER}.{name}"]: vllms for name, vllms in own.items()}
    monkeypatch.setattr(target_inputs, "original", lambda route: routes[route])
    kernels = module("kernels", target_inputs=launch)
    monkeypatch.setitem(sys.modules, f"{step_prep.__name__}.kernels", kernels)
    monkeypatch.setattr(step_prep, "kernels", kernels, raising=False)
    state.calls = SimpleNamespace(
        **{name: hooked(ROUTES[f"{RUNNER}.{name}"], vllms) for name, vllms in own.items()}
    )
    state.spec = recorded(Speculator(model=Draft()))
    return state


def prepared(target, reqs=2, drafts=True, prefill=False, other_rows=False):
    """prepare_inputs' calls of a batch of ``reqs`` requests of 6 tokens (5 drafts each when ``drafts``), with
    prefills where ``prefill``, the last reading other requests where ``other_rows``: the rows, the logits' indices,
    the sequence lengths."""
    calls = target.calls
    idx_mapping = torch.arange(reqs, dtype=torch.int64)
    query_start_loc = torch.arange(reqs + 1, dtype=torch.int32) * 6
    cu_num_logits = query_start_loc.clone() if drafts else torch.arange(reqs + 1, dtype=torch.int32)
    num_logits = int(cu_num_logits[-1])
    rows = calls.expand_idx_mapping(idx_mapping, num_logits, cu_num_logits, 6) if drafts else None
    if prefill:
        calls.prepare_prefill_inputs(*[None] * 7)
    pos, seq_lens, input_ids = (
        torch.zeros(64, dtype=torch.int64),
        torch.zeros(8, dtype=torch.int32),
        torch.zeros(64),
    )
    calls.prepare_pos_seq_lens(idx_mapping, query_start_loc, torch.zeros(8, dtype=torch.int32), pos, seq_lens)
    logits_indices = calls.combine_sampled_and_draft_tokens(
        input_ids,
        idx_mapping.clone() if other_rows else idx_mapping,
        torch.zeros(8, dtype=torch.int32),
        query_start_loc,
        seq_lens[:reqs],
        torch.zeros(8, dtype=torch.int32),
        torch.zeros(8, 5, dtype=torch.int32),
        cu_num_logits,
        num_logits,
    )
    return rows, logits_indices, seq_lens


def test_the_steps_inputs_are_one_launch_at_its_input_ids(target):
    for drafts in (True, False):
        prepared(target, drafts=drafts)  # the shape's first: the check
        target.runs.clear()
        rows, logits_indices, seq_lens = prepared(target, drafts=drafts)
        assert target.runs == [("one launch", drafts)]
        assert logits_indices.tolist() == list(range(12 if drafts else 2))
        assert seq_lens.eq(9).all()
        if drafts:
            assert rows[0].eq(7).all() and rows[1].tolist() == list(range(12))


def test_inputs_whose_launch_differs_from_vllms_are_vllms(target, caplog):
    target.skew = 1
    with caplog.at_level(logging.WARNING):
        _, _, seq_lens = prepared(target, reqs=3)
    assert "differs from vLLM's" in caplog.text
    assert seq_lens.eq(9).all()
    target.runs.clear()
    prepared(target, reqs=3)
    assert target.runs == ["expand", "positions", "combine"]


def test_a_batch_with_prefills_or_calls_of_other_requests_are_vllms(target):
    # a prompt's step: vLLM's calls, the held one first, and no check of its shape
    rows, _, _ = prepared(target, reqs=4, prefill=True)
    assert target.runs == ["expand", "prefill", "positions", "combine"]
    assert rows[0].eq(7).all() and rows[1].tolist() == list(range(24))
    target.runs.clear()
    prepared(target, reqs=4, other_rows=True)
    assert target.runs == ["expand", "positions", "combine"]
    target.runs.clear()
    prepared(target, reqs=4)  # the next batch, without prefills: its shape's check, then one launch
    target.runs.clear()
    prepared(target, reqs=4)
    assert target.runs == [("one launch", True)]


def test_inputs_inside_a_capture_or_with_the_route_off_are_vllms(target, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    prepared(target, reqs=5)
    assert target.runs == ["expand", "positions", "combine"]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setenv("AKLR_DISABLE", target_inputs.ROUTE_ID)
    env.reset_cache("AKLR_DISABLE")
    target.runs.clear()
    prepared(target, reqs=5)
    assert target.runs == ["expand", "positions", "combine"]


# ---- the target's compressed slot mappings --------------------------------------------------------------------


@pytest.fixture
def slots(monkeypatch, vllm):
    """vLLM's get_compressed_slot_mapping as the sparse MLA and indexer builds call it (``call``, the route in
    front) and its one launch, recording (``runs``): each fills the buffer with -1 and writes 5 into the tokens';
    ``skew`` is added to what the launch writes. A DeepSeek-V4.1 DSpark speculator is recorded."""
    state = SimpleNamespace(runs=[], skew=0)

    def writes(call, skew=0):
        out = call[7]
        out.fill_(-1)
        out[: call[0]] = 5 + skew

    def vllms(*call):
        state.runs.append("vllm")
        if call[7] is None:
            return torch.full((call[0],), 5)
        writes(call)
        return call[7][: call[0]]

    def launch(call):
        state.runs.append("one launch")
        writes(call, state.skew)

    monkeypatch.setattr(compressed_slots, "original", lambda route, callee=None: vllms)
    kernels = module("kernels", compressed_slots=launch)
    monkeypatch.setitem(sys.modules, f"{step_prep.__name__}.kernels", kernels)
    monkeypatch.setattr(step_prep, "kernels", kernels, raising=False)
    state.call = hooked(SLOTS, vllms)
    state.spec = recorded(Speculator(model=Draft()))
    return state


def slots_of(slots, tokens=6, out=True, dtype=torch.int64):
    """A build's compressed slot mapping of a batch of ``tokens`` tokens, into a buffer of 32 where ``out``."""
    buffer = torch.zeros(32, dtype=dtype) if out else None
    block_table = torch.zeros(2, 4, dtype=torch.int32)
    return slots.call(
        tokens, torch.arange(tokens), torch.tensor([0, tokens]), torch.tensor([9]), block_table, 64, 2, buffer
    )


def test_a_compressed_slot_mapping_is_one_launch(slots):
    slots_of(slots)  # the shape's first: the check
    slots.runs.clear()
    mapped = slots_of(slots)
    assert slots.runs == ["one launch"]
    assert mapped.tolist() == [5] * 6


def test_a_compressed_slot_mapping_whose_launch_differs_from_vllms_is_vllms(slots, caplog):
    slots.skew = 1
    with caplog.at_level(logging.WARNING):
        assert slots_of(slots, tokens=7).tolist() == [5] * 7
    assert "differs from vLLM's" in caplog.text
    slots.runs.clear()
    slots_of(slots, tokens=7)
    assert slots.runs == ["vllm"]


def test_a_compressed_slot_mapping_of_a_prompts_step_is_vllms_unchecked(slots):
    # 13 tokens of two requests: more than their verifies' 12 rows
    assert slots_of(slots, tokens=13).tolist() == [5] * 13
    assert slots.runs == ["vllm"]


def test_compressed_slot_mappings_without_a_buffer_inside_a_capture_or_off_are_vllms(slots, monkeypatch):
    for call in (
        lambda: slots_of(slots, tokens=8, out=False),
        lambda: slots_of(slots, tokens=8, dtype=torch.int32),
    ):
        slots.runs.clear()
        call()
        assert slots.runs == ["vllm"]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    slots.runs.clear()
    slots_of(slots, tokens=8)
    assert slots.runs == ["vllm"]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setenv("AKLR_DISABLE", compressed_slots.ROUTE_ID)
    env.reset_cache("AKLR_DISABLE")
    slots.runs.clear()
    slots_of(slots, tokens=8)
    assert slots.runs == ["vllm"]


# ---- the embeddings: one launch from the whole table every rank keeps -----------------------------------------

MODEL = "vllm.models.deepseek_v41.amd.model"
VOCAB, DIM = 40, 8


class Embedding:
    """vLLM's VocabParallelEmbedding of rank 0 of two: its shard of a ``table`` of VOCAB rows. Called (vLLM's
    forward), each id's row of the table, the shards' rows summed: 0.0 where the table holds -0.0, zeros for an id
    outside it; the ids it was given (``given``) and its calls (``runs``)."""

    def __init__(self, table, runs, **config):
        self.table, self.runs, self.given = table, runs, []
        self.tp_size, self.disable_tp, self.reduce_results, self.parallel_group = 2, False, True, None
        self.num_embeddings = self.org_vocab_size = self.num_embeddings_padded = VOCAB
        self.num_added_embeddings, self.num_embeddings_per_partition, self.embedding_dim = 0, VOCAB // 2, DIM
        self.quant_method = Unquantized()
        self.weight = table[: VOCAB // 2]
        vars(self).update(config)

    def __call__(self, ids):
        self.runs.append("vllm")
        flat = ids.reshape(-1).long()
        self.given.extend(flat.tolist())
        return rows_of(self.table, flat).view(*ids.shape, DIM)


class Unquantized:
    """vLLM's UnquantizedEmbeddingMethod."""


def rows_of(table, ids, skew=0):
    """Each id's row of ``table`` as vLLM's all-reduce of the shards' rows leaves it (plus ``skew``)."""
    inside = (ids >= 0) & (ids < table.shape[0])
    rows = torch.zeros(len(ids), table.shape[1], dtype=table.dtype)
    rows[inside] = table[ids[inside]] + 0.0
    return rows + skew


@pytest.fixture
def embed(monkeypatch, vllm):
    """DeepseekV4Model's and DSparkDeepseekV4Model's embed_input_ids (``target``, ``draft``, the route in front) of
    models (``model``, ``draft_model``) that share an Embedding of a table with a -0.0; the TP group of two, whose
    collectives are recorded (``collectives``), the other rank's say ``others``; the one launch, recording
    (``runs``), which adds ``skew``."""
    state = SimpleNamespace(runs=[], collectives=[], skew=0, others=True)
    table = torch.arange(VOCAB * DIM, dtype=BF16).view(VOCAB, DIM)
    table[3, 1] = -0.0
    state.table = table

    def all_reduce(flags, op=None, group=None):
        state.collectives.append(("all_reduce", group))
        flags.copy_(torch.minimum(flags, torch.tensor([int(state.others)], dtype=flags.dtype)))

    def all_gather_into_tensor(out, shard, group=None):
        state.collectives.append(("all_gather", group))
        assert torch.equal(shard, table[: VOCAB // 2])
        out.copy_(table)

    def launch(whole, ids):
        state.runs.append("one launch")
        return rows_of(whole, ids, state.skew)

    group = SimpleNamespace(world_size=2, rank_in_group=0, cpu_group="cpu", device_group="device")
    monkeypatch.setitem(sys.modules, "vllm.distributed", module("distributed", get_tp_group=lambda: group))
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.vocab_parallel_embedding",
        module("vocab", VocabParallelEmbedding=Embedding, UnquantizedEmbeddingMethod=Unquantized),
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", all_gather_into_tensor)
    monkeypatch.setattr(
        embedding, "original", lambda route, callee=None: lambda model, ids: model.embed_tokens(ids)
    )
    kernels = module("kernels", embedding=launch)
    monkeypatch.setitem(sys.modules, f"{step_prep.__name__}.kernels", kernels)
    monkeypatch.setattr(step_prep, "kernels", kernels, raising=False)
    native = lambda model, ids: model.embed_tokens(ids)  # noqa: E731
    state.target = hooked(ROUTES[f"{MODEL}.DeepseekV4Model.embed_input_ids"], native)
    state.draft = hooked(ROUTES[f"{DSPARK}.DSparkDeepseekV4Model.embed_input_ids"], native)
    state.model, state.draft_model = models(state)
    return state


def models(embed, **config):
    """A target and a DSpark draft that share a new Embedding (made with ``config``)."""
    shared = Embedding(embed.table, embed.runs, **config)
    KEPT.append(shared)
    target = type("DeepseekV4Model", (), {"__module__": MODEL})()
    draft = type("DSparkDeepseekV4Model", (), {"__module__": DSPARK})()
    target.embed_tokens = draft.embed_tokens = shared
    return target, draft


def same_bytes(a, b):
    return a.shape == b.shape and torch.equal(a.view(torch.int16), b.view(torch.int16))


def test_the_embeddings_are_one_launch_from_the_whole_table_the_ranks_keep_at_the_first_eager_call(embed):
    ids = torch.tensor([3, 7, 25, 0])
    assert same_bytes(embed.target(embed.model, ids), rows_of(embed.table, ids))
    # the whole table gathered once, every id of it and ids outside it compared, the ranks agreeing
    assert ("all_gather", "device") in embed.collectives
    assert set(embed.model.embed_tokens.given) >= {*range(VOCAB), -1, VOCAB}
    assert embed.collectives[-1] == ("all_reduce", "cpu")
    embed.runs.clear()
    embed.collectives.clear()
    ids = torch.tensor([3, 39, 0])
    assert same_bytes(embed.target(embed.model, ids), rows_of(embed.table, ids))
    assert same_bytes(embed.draft(embed.draft_model, ids), rows_of(embed.table, ids))
    assert embed.runs == ["one launch", "one launch"]
    assert embed.collectives == []


def test_embeddings_after_a_capture_decided_nothing_are_decided_at_the_next_eager_call(embed, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    embed.target(embed.model, torch.tensor([1]))
    assert embed.runs == ["vllm"]
    assert embed.collectives == []
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    embed.target(embed.model, torch.tensor([1]))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    embed.runs.clear()
    embed.collectives.clear()
    embed.draft(embed.draft_model, torch.tensor([1, 2]))
    assert embed.runs == ["one launch"]
    assert embed.collectives == []


def test_a_table_whose_launch_differs_from_vllms_or_another_rank_does_not_keep_is_vllms(embed, caplog):
    embed.skew = 1
    with caplog.at_level(logging.WARNING):
        ids = torch.tensor([2, 5])
        assert same_bytes(embed.target(embed.model, ids), rows_of(embed.table, ids))
    assert "differs from vLLM's" in caplog.text
    embed.runs.clear()
    embed.target(embed.model, torch.tensor([2, 5]))
    assert embed.runs == ["vllm"]
    embed.skew, embed.others = 0, False
    target, _ = models(embed)
    embed.runs.clear()
    embed.collectives.clear()
    target_ids = torch.tensor([4])
    assert same_bytes(embed.target(target, target_ids), rows_of(embed.table, target_ids))
    assert ("all_gather", "device") not in embed.collectives
    embed.runs.clear()
    embed.target(target, target_ids)
    assert embed.runs == ["vllm"]


@pytest.mark.parametrize(
    "config",
    [
        {"tp_size": 1},
        {"reduce_results": False},
        {"parallel_group": "another group"},
        {"num_embeddings_padded": VOCAB + 8},
        {"quant_method": None},
    ],
)
def test_embeddings_of_tables_not_split_over_the_tp_group_alone_are_vllms(embed, config):
    target, _ = models(embed, **config)
    embed.target(target, torch.tensor([1]))
    embed.target(target, torch.tensor([1]))
    assert embed.runs == ["vllm", "vllm"]
    assert embed.collectives == []


def test_embeddings_of_other_ids_or_with_the_route_off_are_vllms(embed, monkeypatch):
    for ids in (torch.tensor([[1, 2]]), torch.tensor([1.0])):
        embed.runs.clear()
        embed.target(embed.model, ids)
        assert embed.runs == ["vllm"]
    monkeypatch.setenv("AKLR_DISABLE", embedding.ROUTE_ID)
    env.reset_cache("AKLR_DISABLE")
    embed.runs.clear()
    embed.collectives.clear()
    embed.target(embed.model, torch.tensor([1]))
    assert embed.runs == ["vllm"]
    assert embed.collectives == []


# ---- the target's outputs into vLLM's persistent rows of its capture ------------------------------------------


TargetModel = type("DeepseekV4Model", (), {"__module__": "vllm.models.deepseek_v41.amd.model"})


class FinalNorm(Norm):
    """The target's final norm (vLLM's RMSNorm), its weight times the rows plus ``off``."""

    __hash__ = object.__hash__


class Manager(SimpleNamespace):
    """vLLM's ModelCudaGraphManager as the route reads it: its persistent rows, made at the first warmup."""

    __hash__ = object.__hash__
    hidden_states = ubatch_runner = None
    aux_hidden_states = ()
    use_aux_hidden_state_outputs = True


@pytest.fixture
def head(monkeypatch, vllm):
    """vLLM's runner capturing its graphs (``capture``, the route in front): its graph manager warms the model up
    eagerly, makes its persistent rows of the outputs and captures a graph of the ``mode`` (``capturing``), copying
    the outputs into the rows: its copies of other bytes than the rows' own are ``copies``. The model's forward is its
    final norm of ``ROWS`` rows (the route in front of vLLM's native norm, ``runs``) and three DSpark captures the mono
    layers hand rows to (``capture_rows``). A DeepSeek-V4.1 DSpark speculator is recorded."""
    state = SimpleNamespace(copies=[], runs=[], capturing=False, off=0, vllm=vllm, mode="FULL")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state.capturing)
    modes = SimpleNamespace(FULL="FULL", PIECEWISE="PIECEWISE", NONE="NONE")
    monkeypatch.setitem(sys.modules, "vllm.config", module("config", CUDAGraphMode=modes))
    monkeypatch.setitem(
        sys.modules,
        "vllm.forward_context",
        module(
            "forward_context",
            is_forward_context_available=lambda: True,
            get_forward_context=lambda: SimpleNamespace(
                cudagraph_runtime_mode=state.mode if state.capturing else "NONE"
            ),
        ),
    )

    def native(norm, x, residual=None):
        state.runs.append("vllm")
        return x * norm.weight.data + state.off

    def forward(model):
        x = torch.randn(ROWS, HIDDEN).to(BF16)
        hidden = hooked(FINAL_NORM, native)(model.norm, x)
        aux = []
        for i in range(3):
            rows = head_rows.capture_rows(model, i, ROWS, HIDDEN, x)
            aux.append(torch.empty(ROWS, HIDDEN, dtype=BF16) if rows is None else rows)
            aux[-1].fill_(i)
        return hidden, aux, x

    def store(manager, out, aux):
        if manager.hidden_states is None:
            manager.hidden_states = torch.empty(MAX_TOKENS, HIDDEN, dtype=BF16)
            manager.aux_hidden_states = [torch.empty(MAX_TOKENS, HIDDEN, dtype=BF16) for _ in aux]
        for held, made in zip([manager.hidden_states, *manager.aux_hidden_states], [out, *aux], strict=True):
            if held[:ROWS].data_ptr() != made.data_ptr():
                state.copies.append(made)
            held[:ROWS] = made

    def capture_model(runner, *, profile_only=False):
        manager, model = runner.cudagraph_manager, runner.model.model
        out, aux, x = forward(model)  # the warmup
        store(manager, out, aux)
        state.copies.clear()
        state.capturing = True
        out, aux, x = forward(model)
        store(manager, out, aux)
        state.capturing = False
        state.captured = (out, aux, x)
        return 0

    monkeypatch.setattr(head_rows, "original", {CAPTURE: capture_model, FINAL_NORM: native}.__getitem__)

    def captured(off=0, **manager):
        state.off = off
        model = TargetModel()
        model.norm = FinalNorm()
        KEPT.append(model)
        made = Manager(**manager)
        runner = SimpleNamespace(model=SimpleNamespace(model=model), cudagraph_manager=made)
        hooked(CAPTURE, capture_model)(runner)
        return made, model

    state.captured_by = captured
    state.spec = recorded(Speculator(model=Draft()))
    return state


def test_the_targets_outputs_are_written_into_vllms_rows_inside_its_capture(head):
    manager, model = head.captured_by()
    out, aux, x = head.captured
    assert head.copies == []
    assert out.data_ptr() == manager.hidden_states.data_ptr() and out.shape == (ROWS, HIDDEN)
    assert torch.equal(manager.hidden_states[:ROWS], x * model.norm.weight.data)
    for i, (rows, held) in enumerate(zip(aux, manager.aux_hidden_states, strict=True)):
        assert rows.data_ptr() == held.data_ptr() and bool((held[:ROWS] == i).all())
    assert head.runs == ["vllm", "vllm"]  # the warmup's: vLLM's norm, and the check's


def test_a_final_norm_that_differs_from_vllms_or_another_norm_keeps_vllms_copy(head, caplog):
    with caplog.at_level(logging.WARNING):
        manager, model = head.captured_by(off=1)
    assert "final norm differs from vLLM's" in caplog.text
    out, _, x = head.captured
    assert [made.data_ptr() for made in head.copies] == [out.data_ptr()]
    assert torch.equal(manager.hidden_states[:ROWS], x * model.norm.weight.data + 1)
    head.vllm.provider = "native"
    head.copies.clear()
    head.captured_by()
    assert [made.data_ptr() for made in head.copies] == [head.captured[0].data_ptr()]


def test_captures_without_aux_rows_of_other_graphs_or_with_the_route_off_keep_vllms_copies(head, monkeypatch):
    head.captured_by(use_aux_hidden_state_outputs=False)
    assert len(head.copies) == 3  # the captures', into rows vLLM made
    head.captured_by(ubatch_runner=object())
    assert len(head.copies) == 4
    head.mode = "PIECEWISE"
    head.captured_by()
    assert len(head.copies) == 4
    head.mode = "FULL"
    monkeypatch.setenv("AKLR_DISABLE", head_rows.ROUTE_ID)
    env.reset_cache("AKLR_DISABLE")
    head.captured_by()
    assert len(head.copies) == 4


def test_a_served_steps_final_norm_runs_no_check(head):
    _, model = head.captured_by()
    head.runs.clear()
    # a step's row count vLLM's captures never ran: its eager norm is vLLM's, compared with nothing
    assert FINAL_NORM(model.norm, torch.randn(ROWS + 1, HIDDEN).to(BF16)) is FallbackReason.OUT_OF_CONTRACT
    assert head.runs == []


def test_norms_with_a_residual_of_another_model_or_outside_a_capture_and_rows_unlike_are_vllms(head):
    _, model = head.captured_by()
    x = torch.randn(ROWS, HIDDEN).to(BF16)
    assert FINAL_NORM(model.norm, x) is FallbackReason.OUT_OF_CONTRACT
    head.capturing = True
    assert FINAL_NORM(FinalNorm(), x) is FallbackReason.OUT_OF_CONTRACT
    assert FINAL_NORM(model.norm, x, torch.zeros_like(x)) is FallbackReason.OUT_OF_CONTRACT
    assert head_rows.capture_rows(model, 0, ROWS, HIDDEN, x) is not None
    for unlike in (
        (TargetModel(), 0, ROWS, HIDDEN, x),
        (model, 3, ROWS, HIDDEN, x),
        (model, 0, ROWS, HIDDEN + 8, x),
        (model, 0, MAX_TOKENS + 1, HIDDEN, x),
        (model, 0, ROWS, HIDDEN, x.float()),
    ):
        assert head_rows.capture_rows(*unlike) is None
