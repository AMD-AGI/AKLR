# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The routes of Kimi-K3's KDA on sglang's Triton backend: the prefill (TritonKDAKernel.extend, on stand-ins of
sglang 0.5.22 and 0.5.23, whose extend takes the same parameters) and 0.5.23's chain verify in ReplaySSM ring mode
(KDAAttnBackend._forward_target_verify); and the KDA layer's input projection in front of them on 0.5.23
(KimiK3DeltaAttention.forward_qkvbfg_fused, its merged in-projection off); and the layer's forward in a dense chain
verify, f_b and o_norm taken into the verify (KimiK3DeltaAttention.forward); and the lower-precision copies of the
in-projection and the MoE front the plugin makes after the weights load, and the routes that read them
(k3_fp8_linear). How the KDA backend's and the layer's calls map onto the ops and which calls stay with
sglang."""

import inspect
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.k3_fp8_linear import api as fp8_api
from aklr.plugins.sglang.layers.kda_in_proj import api as in_proj_api
from aklr.plugins.sglang.layers.kda_in_proj.contract import KIMI_K3_KDA_IN_PROJ
from aklr.plugins.sglang.layers.kda_triton import api
from aklr.plugins.sglang.layers.kda_triton.contract import (
    KIMI_K3_SGL_KDA_VERIFY,
    KIMI_K3_SGL_KDA_VERIFY_GATED,
)

TARGET = "sglang.srt.layers.attention.linear.kernels.kda_triton.TritonKDAKernel.extend"
(EXTEND,) = (declared.route for declared in hook.routes() if declared.target == TARGET)

HEADS, DIM, SLOTS = 2, 128, 5
# a row of sglang's [f_a | b] projection at this head count (f_a, b, the pad): beta is a column slice of it. The pad
# keeps a multiple of 8 rows, as sglang's does, and makes the in-projection merged over it whole 16-row tiles, as at TP8
BFA = DIM + HEADS + 14

# sglang 0.5.22's and 0.5.23's TritonKDAKernel.extend (srt/layers/attention/linear/kernels/kda_triton.py)
P, K, V = (
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
    inspect.Parameter.KEYWORD_ONLY,
    inspect.Parameter.VAR_KEYWORD,
)
EMPTY = inspect.Parameter.empty
SGLANG_EXTEND = [
    *[(n, P, EMPTY) for n in ("self", "q", "k", "v", "g", "beta")],
    *[(n, K, EMPTY) for n in ("ssm_states", "cache_indices", "query_start_loc")],
    ("A_log", K, None),
    ("dt_bias", K, None),
    ("lower_bound", K, None),
    ("beta_is_raw", K, False),
    ("return_intermediate_states", K, False),
    ("kwargs", V, EMPTY),
]


def parameters(fn):
    return [(p.name, p.kind, p.default) for p in inspect.signature(fn).parameters.values()]


def test_the_route_takes_sglangs_parameters():
    assert parameters(EXTEND) == SGLANG_EXTEND


@pytest.fixture(autouse=True)
def no_capture_and_no_hip_prefill(monkeypatch):
    """A CPU torch: no graph capture; and sglang without its own HIP prefill (0.5.22's kda_triton module)."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setitem(sys.modules, TARGET.rpartition(".")[0].rpartition(".")[0], ModuleType("kda_triton"))


def randn(gen, *shape, scale=1.0):
    return (torch.randn(*shape, generator=gen) * scale).to(torch.bfloat16)


def layer_operands(gen, n):
    """What the KDA backend hands the kernel for n tokens: q, k and v [1, n, heads, dim] split from the convolution's
    output rows, beta [1, n, heads] a column slice of the [f_a | b] projection, the layer's A_log [1, 1, heads, 1] and
    dt_bias, and the state pool [slots, heads, v, k]."""
    conv = randn(gen, n, 3 * HEADS * DIM)
    q, k, v = (x.unflatten(-1, (HEADS, DIM)).unsqueeze(0) for x in conv.split(HEADS * DIM, dim=-1))
    bfa = randn(gen, n, BFA)
    return conv, dict(
        q=q,
        k=k,
        v=v,
        b=bfa[:, DIM : DIM + HEADS].unsqueeze(0),
        A_log=torch.rand(1, 1, HEADS, 1, generator=gen).add(1).log(),
        dt_bias=torch.randn(HEADS * DIM, generator=gen),
        ssm_states=torch.randn(SLOTS, HEADS, DIM, DIM, generator=gen),
        lower_bound=-5.0,
    )


class Op:
    """An op as the route sees it: takes every call (``reason`` None) or declines it, and returns the output rows
    [tokens, heads, dim] of its qkv."""

    def __init__(self, reason=None):
        self.reason, self.calls = reason, []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.reason is not None:
            return self.reason
        rows = args[0] if args else kwargs["mixed_qkv"]
        return torch.zeros(rows.shape[0], HEADS, DIM, dtype=torch.bfloat16)


def unasked():
    return lambda *args, **kwargs: pytest.fail("the op ran")


# ---- prefill


def prefill_call(seqlens, indices, **kwargs):
    """A forward_extend call: the gate [1, n, heads, dim], raw beta, the lengths on the host."""
    gen = torch.Generator().manual_seed(1)
    n = sum(seqlens)
    conv, call = layer_operands(gen, n)
    bounds = [0]
    for length in seqlens:
        bounds.append(bounds[-1] + length)
    call.update(
        g=randn(gen, 1, n, HEADS, DIM, scale=DIM**-0.5),
        beta=call.pop("b"),
        cache_indices=torch.tensor(indices, dtype=torch.int32),
        query_start_loc=torch.tensor(bounds, dtype=torch.int32),
        beta_is_raw=True,
        extend_seq_lens_cpu=list(seqlens),
        extend_prefix_lens=torch.zeros(len(seqlens), dtype=torch.int64),
        layer_id=3,
        is_spec_decode=False,
        return_intermediate_states=False,
        track_ssm_h_src=None,
        track_state=None,
        track_chunk_idx=None,
        state_checkpoint_cu_starts=None,
        num_state_checkpoints=None,
        state_checkpoint_every_n_tokens=None,
        state_checkpoint_indices=None,
        track_ssm_h_batch_src=None,
    )
    call.update(kwargs)
    return conv, call


# operands the KDA backend hands over otherwise than the op takes them
OPERAND_CHANGES = {
    "unpacked": lambda c: c.update(q=c["q"].clone(), k=c["k"].clone(), v=c["v"].clone()),
    "fp16": lambda c: c.update(q=c["q"].half(), k=c["k"].half(), v=c["v"].half()),
    "gate_strided": lambda c: c.update(g=c["g"].transpose(2, 3).contiguous().transpose(2, 3)),
    "beta_fp32": lambda c: c.update(beta=c["beta"].float()),
    "bf16_state": lambda c: c.update(ssm_states=c["ssm_states"].to(torch.bfloat16)),
    "state_k_major": lambda c: c.update(ssm_states=c["ssm_states"].transpose(-1, -2)),
    # rows of beta 2**29 elements apart: the 8th past the kernels' int32 element offsets
    "beta_past_int32": lambda c: c.update(
        beta=torch.empty_strided(c["beta"].shape, (2**32, 2**29, 1), dtype=torch.bfloat16, device="meta")
    ),
}


@pytest.fixture
def prefill_ops(monkeypatch):
    plain, track = Op(), Op()
    monkeypatch.setattr(api, "kimi_k3_sgl_kda_prefill", plain)
    monkeypatch.setattr(api, "kimi_k3_sgl_kda_prefill_track", track)
    return plain, track


@pytest.mark.parametrize("indices", [[2, 0], [4, -1]], ids=["slots", "padded_row"])
def test_a_prefill_runs_the_op_on_the_views_of_sglangs_operands(prefill_ops, indices):
    conv, call = prefill_call((5, 3), indices)
    pool = call["ssm_states"]
    out = EXTEND(None, **call)
    assert out.shape == (1, 8, HEADS, DIM) and out.dtype == torch.bfloat16
    plain, track = prefill_ops
    ((args, kwargs),) = plain.calls
    assert not track.calls
    qkv, raw_g, raw_beta, a_log, g_bias, state_cache, state_indices, cu_seqlens = args
    assert qkv.data_ptr() == conv.data_ptr() and qkv.shape == (8, 3 * HEADS, DIM)
    assert raw_g.data_ptr() == call["g"].data_ptr() and raw_g.shape == (8, HEADS, DIM)
    assert raw_beta.data_ptr() == call["beta"].data_ptr() and raw_beta.shape == (8, HEADS, 1)
    assert raw_beta.stride(0) == BFA
    assert state_cache.data_ptr() == pool.data_ptr() and state_cache.shape == (SLOTS, HEADS * DIM, DIM)
    assert a_log.shape == (HEADS,) and g_bias.shape == (HEADS, DIM)
    assert state_indices is call["cache_indices"] and cu_seqlens is call["query_start_loc"]
    assert kwargs == {"storage": "strided_beta", "scale": DIM**-0.5, "lower_bound": -5.0}


def test_a_prefill_with_snapshots_hands_track_state_to_the_track_op(prefill_ops):
    chunks = torch.tensor([1, -1], dtype=torch.int32)
    _, call = prefill_call(
        (70, 66),
        [2, 3],
        return_intermediate_states=True,
        track_state=torch.zeros(2, HEADS, DIM, DIM),
        track_chunk_idx=chunks,
        track_ssm_h_src=torch.tensor([0]),
    )
    out, h = EXTEND(None, **call)
    assert h is None  # the backend reads track_state, never h, when it passes one
    assert out.shape == (1, 136, HEADS, DIM)
    plain, track = prefill_ops
    ((args, kwargs),) = track.calls
    assert not plain.calls
    assert args[7] is call["query_start_loc"] and args[8] is chunks
    assert args[9].data_ptr() == call["track_state"].data_ptr() and args[9].shape == (2, HEADS * DIM, DIM)
    assert kwargs == {"storage": "strided_beta", "scale": DIM**-0.5, "lower_bound": -5.0}


def test_aligned_only_tracking_serves_the_plain_prefill(prefill_ops):
    """Every tracked row chunk-aligned: the backend reads the final state from the pool, no snapshot, no h."""
    _, call = prefill_call((5, 3), [2, 0], return_intermediate_states=True, track_ssm_h_src=torch.tensor([]))
    out, h = EXTEND(None, **call)
    assert h is None and out.shape == (1, 8, HEADS, DIM)
    plain, track = prefill_ops
    assert len(plain.calls) == 1 and not track.calls


@pytest.mark.parametrize(
    "change",
    [
        {"lower_bound": None},
        {"A_log": None},
        {"beta_is_raw": False},
        {"is_spec_decode": True},
        {"chunk_indices": torch.zeros(1, 2, dtype=torch.int32)},  # a breakable prefill graph's padded tables
        {"return_intermediate_states": True, "track_ssm_h_src": torch.tensor([3])},  # wants h
        {"return_intermediate_states": True},  # wants h: sglang's track_ssm_h_src unknown
        {"track_state": torch.zeros(2, HEADS, DIM, DIM)},  # a snapshot without its chunks
        {"extend_seq_lens_cpu": None},
        {"extend_seq_lens_cpu": [5, 4]},  # rows past the sequences
        {"cache_indices": torch.tensor([2, 0])},  # int64
        {"query_start_loc": torch.tensor([0, 8], dtype=torch.int32)},
        "unpacked",
        "fp16",
        "gate_strided",
        "beta_fp32",
        "bf16_state",
        "state_k_major",
        "beta_past_int32",
    ],
    ids=[
        "no_lower_bound",
        "no_A_log",
        "beta_activated",
        "spec_decode",
        "graph_tables",
        "wants_h",
        "wants_h_unknown",
        "snapshot_without_chunks",
        "no_lengths",
        "padded_rows",
        "int64_slots",
        "offsets",
        "unpacked",
        "fp16",
        "gate_strided",
        "beta_fp32",
        "bf16_state",
        "state_k_major",
        "beta_past_int32",
    ],  # fmt: skip
)
def test_other_prefills_stay_with_sglang(monkeypatch, change):
    monkeypatch.setattr(api, "kimi_k3_sgl_kda_prefill", unasked())
    monkeypatch.setattr(api, "kimi_k3_sgl_kda_prefill_track", unasked())
    _, call = prefill_call((5, 3), [2, 0])
    if isinstance(change, str):
        OPERAND_CHANGES[change](call)
    else:
        call.update(change)
    assert EXTEND(None, **call) is FallbackReason.OUT_OF_CONTRACT


def test_a_dense_beta_is_row_major(prefill_ops):
    _, call = prefill_call((5, 3), [2, 0])
    call["beta"] = call["beta"].contiguous()
    EXTEND(None, **call)
    assert prefill_ops[0].calls[0][1]["storage"] == "row_major"


def test_a_prefill_in_a_graph_capture_stays_with_sglang(monkeypatch):
    monkeypatch.setattr(api, "kimi_k3_sgl_kda_prefill", unasked())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    _, call = prefill_call((5, 3), [2, 0])
    call["q"] = SimpleNamespace(device=torch.device("cuda"))  # a capture happens on the device
    assert EXTEND(None, **call) is FallbackReason.OUT_OF_CONTRACT


def test_a_declined_prefill_goes_back_to_sglang(monkeypatch):
    monkeypatch.setattr(api, "kimi_k3_sgl_kda_prefill", Op(reason=FallbackReason.NO_WORKLOAD))
    _, call = prefill_call((5, 3), [2, 0])
    assert EXTEND(None, **call) is FallbackReason.NO_WORKLOAD


# ---- chain verify (sglang 0.5.23, ReplaySSM ring mode)

VERIFY_TARGET = "sglang.srt.layers.attention.linear.kda_backend.KDAAttnBackend._forward_target_verify"
(VERIFY,) = (declared.route for declared in hook.routes() if declared.target == VERIFY_TARGET)
# sglang 0.5.23's KDAAttnBackend._forward_target_verify (srt/layers/attention/linear/kda_backend.py)
SGLANG_TARGET_VERIFY = [(n, P, EMPTY) for n in ("self", "layer", "forward_batch", "mixed_qkv", "a", "b")]

# two requests' chains of four draft tokens; sglang's request pool (a window line a request, then the padding
# requests' line) and the rows of a slot's ring
REQUESTS, STEPS, POOL, RING = 2, 4, 4, 8
TOKENS, CONV = REQUESTS * STEPS, 3 * HEADS * DIM
# a row of sglang's fused in-projection at this head count, [q, k, v | g | f_a | b | pad to 8]: the convolution
# input and beta are column slices of it
SPLIT = (CONV, HEADS * DIM, DIM, HEADS, 6)
ROW = sum(SPLIT)
CODEC = FastKeyCodec.from_contract(KIMI_K3_SGL_KDA_VERIFY)
FAST_KEY = FastKeyFnGenerator(CODEC, torch.device("cpu")).generate()


def test_the_verify_route_takes_sglangs_parameters():
    assert parameters(VERIFY) == SGLANG_TARGET_VERIFY


def point_of(call):
    """The contract's Point of a call the route hands the op, the api's defaults filled in; None outside the
    contract."""
    key = FAST_KEY({p.name: call.get(p.name, p.default) for p in KIMI_K3_SGL_KDA_VERIFY.api_params})
    return None if key is None else CODEC.to_point(key)


class TritonKDAKernel:
    """sglang's Triton KDA kernel as the backend's dispatcher holds it for verify: the route knows it by name."""


class FlashInferKDAKernel:
    """Another of sglang's verify kernels."""


def dispatcher(kernel, is_nv_cutedsl=False):
    """The backend's kernel dispatcher, as far as the route reads it."""
    return SimpleNamespace(
        verify_kernel=kernel, verify_backend=SimpleNamespace(is_nv_cutedsl=lambda: is_nv_cutedsl)
    )


def spec_info(draft_token_num=STEPS, ragged_verify_layout=None):
    return SimpleNamespace(draft_token_num=draft_token_num, ragged_verify_layout=ragged_verify_layout)


@pytest.fixture
def verify(monkeypatch):
    """A dense chain verify as the KDA backend's forward_extend hands it over under
    --enable-linear-replayssm-spec: the layer, its cache with the rings and no per-step snapshots, the metadata of
    chains, and the projections, the convolution input and beta column slices of the fused in-projection's output,
    the gate dense. On stand-ins of the sglang modules the route imports (off CUDA, PP spec's stable rows off) and
    of the op, which takes every call. ``run`` calls the route on them as they are then."""
    sglang = SimpleNamespace(is_cuda=False, stable_rows=False, selections=[])

    def select_verify_intermediate_state_indices(default_indices, req_pool_indices, valid, pool_size):
        # srt/layers/attention/linear/utils.py
        sglang.selections.append((default_indices, req_pool_indices, valid, pool_size))
        if not sglang.stable_rows:
            return default_indices
        req_rows = req_pool_indices[: valid.shape[0]]
        return torch.where(valid, req_rows, torch.full_like(req_rows, pool_size)).to(torch.int32)

    linear = ModuleType("sglang.srt.layers.attention.linear")
    linear.kda_backend = SimpleNamespace(is_cuda=lambda: sglang.is_cuda)
    linear.utils = SimpleNamespace(
        pp_spec_stable_rows_enabled=lambda: sglang.stable_rows,
        select_verify_intermediate_state_indices=select_verify_intermediate_state_indices,
    )
    monkeypatch.setitem(sys.modules, linear.__name__, linear)
    op = Op()
    monkeypatch.setattr(api, "kimi_k3_sgl_kda_verify", op)

    gen = torch.Generator().manual_seed(3)
    mixed_qkv, _, _, beta, _ = randn(gen, TOKENS, ROW).split(SPLIT, dim=-1)
    layer = SimpleNamespace(
        layer_id=3,
        num_q_heads=HEADS,
        num_k_heads=HEADS,
        num_v_heads=HEADS,
        head_q_dim=DIM,
        head_k_dim=DIM,
        head_v_dim=DIM,
        conv_weights=torch.randn(CONV, 4, generator=gen),
        bias=None,
        A_log=torch.zeros(1, 1, HEADS, 1),
        dt_bias=torch.zeros(HEADS * DIM),
        lower_bound=-5.0,
    )
    cache = SimpleNamespace(
        conv=[torch.zeros(SLOTS, 3, CONV, dtype=torch.bfloat16)],
        temporal=torch.zeros(SLOTS, HEADS, DIM, DIM),
        intermediate_ssm=None,
        intermediate_conv_window=[torch.zeros(POOL + 1, STEPS, 3, CONV, dtype=torch.bfloat16)],
        replayssm_rawv=torch.zeros(SLOTS, HEADS, RING, DIM, dtype=torch.bfloat16),
        replayssm_rawk=torch.zeros(SLOTS, HEADS, RING, DIM, dtype=torch.bfloat16),
        replayssm_g=torch.zeros(SLOTS, HEADS, RING, DIM),
        replayssm_beta=torch.zeros(SLOTS, HEADS, RING),
    )
    metadata = SimpleNamespace(
        mamba_cache_indices=torch.tensor([4, 1], dtype=torch.int32),
        query_start_loc=torch.arange(REQUESTS + 1, dtype=torch.int32) * STEPS,
        retrieve_next_token=None,
        retrieve_next_sibling=None,
        retrieve_parent_token=None,
    )
    backend = SimpleNamespace(
        forward_metadata=metadata,
        kernel_dispatcher=dispatcher(TritonKDAKernel()),
        req_to_token_pool=SimpleNamespace(mamba2_layer_cache={layer.layer_id: cache}.__getitem__, size=POOL),
        verify_intermediate_state_indices=torch.arange(POOL, dtype=torch.int32),
        accept_lens_pool=None,
    )
    call = SimpleNamespace(
        sglang=sglang,
        op=op,
        backend=backend,
        layer=layer,
        cache=cache,
        metadata=metadata,
        batch=SimpleNamespace(spec_info=spec_info(), req_pool_indices=torch.tensor([3, 0])),
        mixed_qkv=mixed_qkv,
        a=randn(gen, TOKENS, HEADS * DIM),
        b=beta,
    )
    call.run = lambda: VERIFY(call.backend, call.layer, call.batch, call.mixed_qkv, call.a, call.b)
    return call


def test_a_chain_verify_runs_the_op_on_views_of_sglangs_projections_and_pools(verify):
    """The projections' rows apart, as the fused in-projection leaves them: the op reads them where they are
    (strided_rows), and the weights, pools, windows and rings as the layer and its cache hold them; its output goes
    back as sglang's [1, tokens, heads, dim]."""
    out = verify.run()
    ((args, call),) = verify.op.calls
    assert not args and out.shape == (1, TOKENS, HEADS, DIM) and out.dtype == torch.bfloat16

    qkv, gate, beta = call["mixed_qkv"], call["a"], call["b"]
    assert qkv.shape == (TOKENS, 3 * HEADS, DIM) and qkv.stride() == (ROW, DIM, 1)
    assert gate.shape == (TOKENS, HEADS, DIM) and gate.is_contiguous()
    assert beta.shape == (TOKENS, HEADS, 1) and beta.stride() == (ROW, 1, 1)
    assert (qkv.data_ptr(), gate.data_ptr(), beta.data_ptr()) == (
        verify.mixed_qkv.data_ptr(),
        verify.a.data_ptr(),
        verify.b.data_ptr(),
    )
    layer, cache = verify.layer, verify.cache
    held = {
        "conv_weight": layer.conv_weights,
        "conv_state": cache.conv[0],
        "conv_window": cache.intermediate_conv_window[0],
        "ssm_state": cache.temporal,
        "ring_v": cache.replayssm_rawv,
        "ring_k": cache.replayssm_rawk,
        "ring_g": cache.replayssm_g,
        "ring_beta": cache.replayssm_beta,
    }
    assert all(call[name] is tensor for name, tensor in held.items())
    assert call["a_log"].shape == (HEADS,) and call["a_log"].data_ptr() == layer.A_log.data_ptr()
    assert call["dt_bias"].shape == (HEADS, DIM) and call["dt_bias"].data_ptr() == layer.dt_bias.data_ptr()
    slots, lines = call["cache_indices"], call["window_indices"]
    assert slots.tolist() == [4, 1] and slots.data_ptr() == verify.metadata.mamba_cache_indices.data_ptr()
    assert lines.tolist() == [0, 1]
    assert lines.data_ptr() == verify.backend.verify_intermediate_state_indices.data_ptr()
    # the mask of live slots, which only PP spec's stable rows read, is not computed
    assert verify.sglang.selections == []
    scalars = {n: v for n, v in call.items() if not isinstance(v, torch.Tensor)}
    assert scalars == {"storage": "strided_rows", "scale": DIM**-0.5, "lower_bound": -5.0}

    point = point_of(call)
    assert point.layout_variant_name == "strided_rows" and point.attrs == {"has_lower_bound": True}
    assert point.axes == {
        "n_requests": REQUESTS,
        "n_verify_tokens": STEPS,
        "n_tokens": TOKENS,
        "n_heads": HEADS,
        "n_slots": SLOTS,
        "n_lines": POOL + 1,
        "ring_len": RING,
    }


def test_a_layer_without_a_gate_floor_verifies_on_the_softplus_gate(verify):
    """sglang's Triton verify kernel takes the softplus gate at beta 1 and threshold 20
    (TritonKDAKernel.target_verify)."""
    verify.layer.lower_bound = None
    verify.run()
    ((_, call),) = verify.op.calls
    scalars = {n: v for n, v in call.items() if not isinstance(v, torch.Tensor)}
    assert scalars == {
        "storage": "strided_rows",
        "scale": DIM**-0.5,
        "softplus_beta": 1.0,
        "softplus_threshold": 20.0,
    }
    assert point_of(call).attrs == {"has_lower_bound": False}


@pytest.mark.parametrize("extra", [0, 3], ids=["dense", "rows_off_eight_channels"])
def test_dense_projections_go_to_the_verify_op_as_rows_too(verify, extra):
    """A dense tensor is rows a row apart: the same layout, the same kernels; so are rows apart by a distance that is
    no multiple of eight channels (the kernel copies those dense)."""
    rows = torch.zeros(TOKENS, CONV + extra, dtype=torch.bfloat16)[:, :CONV]
    verify.mixed_qkv, verify.b = rows.copy_(verify.mixed_qkv), verify.b.contiguous()
    verify.run()
    ((_, call),) = verify.op.calls
    assert call["storage"] == "strided_rows"
    assert (call["mixed_qkv"].data_ptr(), call["b"].data_ptr()) == (
        verify.mixed_qkv.data_ptr(),
        verify.b.data_ptr(),
    )
    assert point_of(call).layout_variant_name == "strided_rows"


def test_under_pp_spec_each_request_takes_its_own_window_line(verify):
    """SGLANG_ENABLE_PP_SPEC: sglang's select_verify_intermediate_state_indices, on the mask of live slots, gives a
    live request the line of its row in the request pool and a padding request the line past the pool."""
    verify.sglang.stable_rows = True
    verify.metadata.mamba_cache_indices = torch.tensor([4, -1], dtype=torch.int32)
    verify.run()
    ((_, call),) = verify.op.calls
    assert call["window_indices"].tolist() == [3, POOL] and call["window_indices"].dtype == torch.int32
    ((default, rows, live, pool_size),) = verify.sglang.selections
    assert default is verify.backend.verify_intermediate_state_indices
    assert rows is verify.batch.req_pool_indices and live.tolist() == [True, False] and pool_size == POOL
    assert point_of(call) is not None


def test_the_nv_cutedsl_backend_off_cuda_verifies_on_the_triton_kernel(verify):
    """sglang's dispatcher holds the Triton kernel for verify under the nv_cutedsl backend, whose CuTe kernel takes
    the call on CUDA only (_can_run_dspark_cutedsl_mtp)."""
    verify.backend.kernel_dispatcher = dispatcher(TritonKDAKernel(), is_nv_cutedsl=True)
    assert verify.run().shape == (1, TOKENS, HEADS, DIM)
    assert len(verify.op.calls) == 1


def changed(**fields):
    """A change of a call (a verify's or an in-projection's): each ``holder__field``, or field of the call itself, set
    to its value."""

    def change(call):
        for path, value in fields.items():
            holder, separator, field = path.partition("__")
            setattr(getattr(call, holder) if separator else call, field if separator else holder, value)

    return change


# what keeps a verify with sglang, each named for the reason the route logs
STAYS_WITH_SGLANG = {
    "no_ring": changed(cache__replayssm_rawv=None),
    "snapshots": changed(cache__intermediate_ssm=torch.zeros(1)),
    # sglang without --enable-linear-replayssm-spec
    "snapshot_mode": changed(cache__replayssm_rawv=None, cache__intermediate_ssm=torch.zeros(1)),
    "ragged": changed(batch__spec_info=spec_info(ragged_verify_layout=object())),
    "tree_next_token": changed(metadata__retrieve_next_token=torch.zeros(1)),
    "tree_next_sibling": changed(metadata__retrieve_next_sibling=torch.zeros(1)),
    "tree_parent_token": changed(metadata__retrieve_parent_token=torch.zeros(1)),
    "conv_bias": changed(layer__bias=torch.zeros(CONV)),
    "fused_accept_state": changed(backend__accept_lens_pool=torch.ones(POOL + 1)),
    "other_verify_kernel": changed(backend__kernel_dispatcher=dispatcher(FlashInferKDAKernel())),
    "nv_cutedsl_on_cuda": changed(
        sglang__is_cuda=True, backend__kernel_dispatcher=dispatcher(TritonKDAKernel(), True)
    ),
    "broken_chains": changed(batch__spec_info=spec_info(draft_token_num=3)),
    "more_query_heads": changed(layer__num_q_heads=2 * HEADS),
    "more_key_heads": changed(layer__num_k_heads=2 * HEADS),
    "narrow_query_heads": changed(layer__head_q_dim=DIM // 2),
    "narrow_value_heads": changed(layer__head_v_dim=DIM // 2),
    "narrow_convolution_input": changed(mixed_qkv=torch.zeros(TOKENS, CONV - DIM, dtype=torch.bfloat16)),
    "short_gate": changed(a=torch.zeros(TOKENS, HEADS * DIM - 1, dtype=torch.bfloat16)),
    "wide_beta": changed(b=torch.zeros(TOKENS, HEADS + 1, dtype=torch.bfloat16)),
    "convolution_channels_apart": changed(
        mixed_qkv=torch.zeros(TOKENS, 2 * CONV, dtype=torch.bfloat16)[:, ::2]
    ),
    "gate_rows_apart": changed(
        a=torch.zeros(TOKENS, HEADS * DIM + 8, dtype=torch.bfloat16)[:, : HEADS * DIM]
    ),
    "beta_heads_apart": changed(b=torch.zeros(TOKENS, 2 * HEADS, dtype=torch.bfloat16)[:, ::2]),
    "wide_a_log": changed(layer__A_log=torch.zeros(1, 1, HEADS + 1, 1)),
    "short_dt_bias": changed(layer__dt_bias=torch.zeros(HEADS * DIM - 1)),
}


@pytest.mark.parametrize("change", STAYS_WITH_SGLANG.values(), ids=list(STAYS_WITH_SGLANG))
def test_other_verifies_stay_with_sglang(verify, change):
    change(verify)
    assert verify.run() is FallbackReason.OUT_OF_CONTRACT
    assert not verify.op.calls


def test_a_declined_verify_goes_back_to_sglang(verify, monkeypatch):
    """The op's own answer to the call (no kernel at its Point, or a Point first met inside a graph capture) goes
    back to sglang as it is."""
    monkeypatch.setattr(api, "kimi_k3_sgl_kda_verify", Op(reason=FallbackReason.NOT_WARMED))
    assert verify.run() is FallbackReason.NOT_WARMED


# ---- the input projection (sglang 0.5.23, its merged in-projection off)

IN_PROJ_TARGET = "sglang.srt.models.kimi_k3.KimiK3DeltaAttention.forward_qkvbfg_fused"
(IN_PROJ,) = (declared.route for declared in hook.routes() if declared.target == IN_PROJ_TARGET)
# sglang 0.5.23's KimiK3DeltaAttention.forward_qkvbfg_fused (srt/models/kimi_k3.py)
SGLANG_FORWARD_QKVBFG_FUSED = [("self", P, EMPTY), ("hidden_states", P, EMPTY), ("defer_f_b", P, False)]

# the layer at this head count: its hidden size, the rows a verify step hands it and the [f_a | b] side stream's row
# limit; the [q, k, v | g] columns of the in-projection and the forget gate's (the merged [f_a | b] weight has BFA rows)
MODEL, IN_ROWS, SIDE_STREAM_ROWS = 256, 5, 8
QKVG, FORGET = 4 * HEADS * DIM, HEADS * DIM
IN_PROJ_CODEC = FastKeyCodec.from_contract(KIMI_K3_KDA_IN_PROJ)
IN_PROJ_FAST_KEY = FastKeyFnGenerator(IN_PROJ_CODEC, torch.device("cpu")).generate()


class UnquantizedLinearMethod:
    """sglang's plain linear method: the route takes a projection whose method is exactly this one."""


class Fp8LinearMethod(UnquantizedLinearMethod):
    """Another of sglang's linear methods."""


class KimiK3DeltaAttention:
    """sglang 0.5.23's KDA layer as forward_qkvbfg_fused reads it, by default on the branch the op takes: the full-rank
    gate, the [f_a | b] weight merged at load, the merged in-projection off (a checkpoint with a quant_config), the
    plain bf16 [q, k, v, g] projection."""

    def __init__(
        self,
        weights,
        *,
        full_rank_gate=True,
        merged_bfa=True,
        merged_in_proj=False,
        side_stream=None,
        method=UnquantizedLinearMethod,
        bias=None,
        fa_size=DIM,
    ):
        w_qkvg, w_bfa, w_fb = weights
        self.use_full_rank_gate = full_rank_gate
        self.fused_qkvg_proj = SimpleNamespace(weight=w_qkvg, quant_method=method(), bias=bias)
        self.split_sizes = [3 * HEADS * DIM, HEADS * DIM]
        self._bfa_w = w_bfa if merged_bfa else None
        self._bfa_fa_size, self._bfa_b_size, self._bfa_f_b_w = fa_size, HEADS, w_fb
        self._qkvgbfa_sizes = [3 * HEADS * DIM, HEADS * DIM, DIM, HEADS, 6] if merged_in_proj else None
        self._bfa_alt_stream, self._bfa_bs_limit = side_stream, SIDE_STREAM_ROWS


class InProjOp:
    """kimi_k3_kda_in_proj as the route sees it: takes every call (``reason`` None) or declines it; its outputs are
    the rows' qkvg, bfa ([f_a | b | pad]) and forget gate."""

    def __init__(self):
        self.reason, self.calls, self.outputs = None, [], None

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.reason is not None:
            return self.reason
        gen = torch.Generator().manual_seed(7)
        self.outputs = tuple(randn(gen, kwargs["x"].shape[0], n) for n in (QKVG, BFA, FORGET))
        return self.outputs


@pytest.fixture
def in_proj(monkeypatch):
    """An in-projection of a verify step's rows on the branch the op takes, eager, the server without batch-invariant
    or deterministic inference. On stand-ins of the sglang modules the route imports and of the op, which takes every
    call. ``run`` builds the layer from ``layer``'s settings and calls the route as the call is then."""
    sglang = SimpleNamespace(batch_invariant=False, deterministic=False, capture=False)
    stand_ins = {
        "sglang.srt.batch_invariant_ops": dict(
            is_batch_invariant_mode_enabled=lambda: sglang.batch_invariant
        ),
        "sglang.srt.runtime_context": dict(
            get_exec=lambda: SimpleNamespace(
                deterministic=SimpleNamespace(enable_deterministic_inference=sglang.deterministic)
            )
        ),
        "sglang.srt.model_executor.runner": dict(get_is_capture_mode=lambda: sglang.capture),
        "sglang.srt.layers.quantization.unquant": dict(UnquantizedLinearMethod=UnquantizedLinearMethod),
    }
    for name, attributes in stand_ins.items():
        module = ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    op = InProjOp()
    monkeypatch.setattr(in_proj_api, "kimi_k3_kda_in_proj", op)

    gen = torch.Generator().manual_seed(5)
    call = SimpleNamespace(
        sglang=sglang,
        op=op,
        layer=SimpleNamespace(),
        weights=(randn(gen, QKVG, MODEL), randn(gen, BFA, MODEL), randn(gen, FORGET, DIM)),
        hidden_states=randn(gen, IN_ROWS, MODEL),
        defer_f_b=False,
    )
    call.run = lambda: IN_PROJ(
        KimiK3DeltaAttention(call.weights, **vars(call.layer)), call.hidden_states, call.defer_f_b
    )
    return call


def test_the_in_projection_route_takes_sglangs_parameters():
    assert parameters(IN_PROJ) == SGLANG_FORWARD_QKVBFG_FUSED


# calls on the branch the op takes, besides an eager one: forward_qkvbfg_fused forks the [f_a | b] projection onto
# its side stream only inside a graph capture and up to the stream's row limit
IN_PROJ_SERVED = {
    "eager": changed(),
    "capture_without_side_stream": changed(sglang__capture=True),
    "side_stream_outside_a_capture": changed(layer__side_stream=object()),
    "capture_past_the_side_streams_rows": changed(
        sglang__capture=True,
        layer__side_stream=object(),
        hidden_states=torch.zeros(SIDE_STREAM_ROWS + 1, MODEL, dtype=torch.bfloat16),
    ),
}


@pytest.mark.parametrize("change", IN_PROJ_SERVED.values(), ids=list(IN_PROJ_SERVED))
def test_an_in_projection_returns_sglangs_four_views_of_the_ops_outputs(in_proj, change):
    """The op takes the rows and the layer's three weights as the layer holds them; the route hands sglang its
    (qkv, beta, forget_gate, g): qkv and g split from qkvg, beta the b columns of bfa past f_a, all views."""
    change(in_proj)
    qkv, beta, forget_gate, g = in_proj.run()
    (call,) = in_proj.op.calls
    assert call.keys() == {"x", "w_qkvg", "w_bfa", "w_fb"}
    assert call["x"] is in_proj.hidden_states
    assert all(call[name] is weight for name, weight in zip(("w_qkvg", "w_bfa", "w_fb"), in_proj.weights))

    rows = in_proj.hidden_states.shape[0]
    qkvg, bfa, gate = in_proj.op.outputs
    assert forget_gate is gate
    assert qkv.shape == (rows, 3 * HEADS * DIM) and qkv.data_ptr() == qkvg.data_ptr()
    assert g.shape == (rows, HEADS * DIM) and g.data_ptr() == qkvg[:, 3 * HEADS * DIM :].data_ptr()
    assert qkv.stride() == g.stride() == (QKVG, 1)
    assert beta.shape == (rows, HEADS) and beta.stride() == (BFA, 1)
    assert beta.data_ptr() == bfa[:, DIM:].data_ptr()
    assert torch.equal(torch.cat([qkv, g], dim=1), qkvg) and torch.equal(beta, bfa[:, DIM : DIM + HEADS])

    point = IN_PROJ_CODEC.to_point(
        IN_PROJ_FAST_KEY({p.name: call.get(p.name, p.default) for p in KIMI_K3_KDA_IN_PROJ.api_params})
    )
    assert point.axes == {
        "n_tokens": rows,
        "model_dim": MODEL,
        "qkvg_dim": QKVG,
        "bfa_dim": BFA,
        "fa_dim": DIM,
        "fb_dim": FORGET,
    }


# what keeps an in-projection with sglang, each named for the branch or setup sglang runs it on
IN_PROJ_STAYS_WITH_SGLANG = {
    # a decode whose fused KDA kernel applies f_b itself
    "deferred_f_b": changed(defer_f_b=True),
    "low_rank_gate": changed(layer__full_rank_gate=False),
    "unmerged_bfa": changed(layer__merged_bfa=False),
    "merged_in_projection": changed(layer__merged_in_proj=True),
    # forward_qkvbfg_fused forks [f_a | b] onto its side stream
    "side_stream_capture": changed(sglang__capture=True, layer__side_stream=object()),
    "quantized_projection": changed(layer__method=Fp8LinearMethod),
    "projection_bias": changed(layer__bias=torch.zeros(QKVG, dtype=torch.bfloat16)),
    # f_a narrower than f_b's input: the [f_a | b] rows are not the op's layout
    "padded_f_a": changed(layer__fa_size=DIM - 8),
    # the op's K split follows the row count, so a row would round otherwise in another batch
    "batch_invariant": changed(sglang__batch_invariant=True),
    "deterministic_inference": changed(sglang__deterministic=True),
    "no_rows": changed(hidden_states=torch.zeros(0, MODEL, dtype=torch.bfloat16)),
    "batched_rows": changed(hidden_states=torch.zeros(1, IN_ROWS, MODEL, dtype=torch.bfloat16)),
    "rows_apart": changed(hidden_states=torch.zeros(IN_ROWS, MODEL + 64, dtype=torch.bfloat16)[:, :MODEL]),
}


@pytest.mark.parametrize("change", IN_PROJ_STAYS_WITH_SGLANG.values(), ids=list(IN_PROJ_STAYS_WITH_SGLANG))
def test_other_in_projections_stay_with_sglang(in_proj, change):
    change(in_proj)
    assert in_proj.run() is FallbackReason.OUT_OF_CONTRACT
    assert not in_proj.op.calls


@pytest.mark.parametrize("reason", [FallbackReason.NOT_WARMED, FallbackReason.NO_WORKLOAD])
def test_a_declined_in_projection_goes_back_to_sglang(in_proj, reason):
    """The op's own answer to the call (a Point first met inside a graph capture, or no kernel at its Point) goes back
    to sglang as it is."""
    in_proj.op.reason = reason
    assert in_proj.run() is reason
    assert len(in_proj.op.calls) == 1


# ---- f_b and o_norm in the verify (sglang 0.5.23, a dense chain verify)

FORWARD_TARGET = "sglang.srt.models.kimi_k3.KimiK3DeltaAttention.forward"
(FORWARD,) = (declared.route for declared in hook.routes() if declared.target == FORWARD_TARGET)
# sglang's own call first (an around route), then sglang 0.5.23's KimiK3DeltaAttention.forward (srt/models/kimi_k3.py)
SGLANG_KDA_FORWARD = [
    (n, P, EMPTY) for n in ("orig", "self", "hidden_states", "positions", "forward_batch", "zero_allocator")
]
GATED_CODEC = FastKeyCodec.from_contract(KIMI_K3_SGL_KDA_VERIFY_GATED)
GATED_FAST_KEY = FastKeyFnGenerator(GATED_CODEC, torch.device("cpu")).generate()


def test_the_kda_forward_route_takes_sglangs_parameters():
    assert parameters(FORWARD) == SGLANG_KDA_FORWARD


def tiny_gemm(x, w):
    """sglang's kimi_k3_tiny_gemm, as far as the route uses it: x @ w^T in bf16."""
    return (x.float() @ w.float().T).to(torch.bfloat16)


class InProjFaOp(InProjOp):
    """kimi_k3_kda_in_proj_fa as the route sees it: kimi_k3_kda_in_proj's qkvg and bfa, no forget gate."""

    def __call__(self, **kwargs):
        out = super().__call__(**kwargs)
        if not isinstance(out, FallbackReason):
            self.outputs = out = out[:2]
        return out


class OutputNorm:
    """The layer's o_norm (sglang's FusedRMSNormGated), by default as on Kimi-K3: the sigmoid gate, no bias, bf16."""

    def __init__(self, activation="sigmoid", bias=None, dtype=torch.bfloat16):
        self.activation, self.bias, self.weight, self.eps = (
            activation,
            bias,
            torch.ones(DIM, dtype=dtype),
            1e-5,
        )


class LinearAttention(SimpleNamespace):
    """The layer's attention as the verify route reads it, with sglang's o_norm hand-off: a forward offers the gate,
    then takes back whether the verify consumed it."""

    def offer(self, gate):
        self._k3_onorm_gate, self._k3_onorm_consumed = gate, False

    def withdraw(self):
        self._k3_onorm_gate = None
        return self._k3_onorm_consumed


class KDAAttnBackend(SimpleNamespace):
    """The KDA backend as the verify route reads it, its _forward_target_verify the route (as installed)."""

    def _forward_target_verify(self, layer, forward_batch, mixed_qkv, a, b):
        return VERIFY(self, layer, forward_batch, mixed_qkv, a, b)


class KdaLayer(KimiK3DeltaAttention):
    """sglang 0.5.23's KDA layer on HIP (its fused-decode flag down), its forward in a target verify as sglang's as
    far as the routes see it: the in-projection; o_norm's gate offered to the verify where the flag is up; the verify;
    o_norm where the verify did not consume the gate (``normed``)."""

    def __init__(self, weights, attn, backend):
        super().__init__(weights)
        self.attn, self.backend, self.o_norm, self.normed = attn, backend, OutputNorm(), None
        self._kda_fused_decode_ready = False

    def fused_decode_ready(self):
        return self._kda_fused_decode_ready

    def ready_fused_decode(self):
        """sglang's own fused decode set up, as it is off HIP only."""
        self._kda_fused_decode_ready = True

    def forward(self, hidden_states, positions, forward_batch, zero_allocator):
        qkv, beta, forget_gate, g = IN_PROJ(self, hidden_states, False)
        offered = self.fused_decode_ready()
        if offered:
            self.attn.offer(g)
        a = forget_gate.unflatten(-1, (-1, DIM)).unsqueeze(0)
        out = VERIFY(self.backend, self.attn, forward_batch, qkv, a, beta.unsqueeze(0))
        self.normed = not (offered and self.attn.withdraw())
        return out


@pytest.fixture
def gated(verify, in_proj, monkeypatch):
    """A KDA layer's forward in a dense chain verify: ``in_proj``'s in-projection of the step's rows and ``verify``'s
    chain verify in one layer, on the branch the gated op takes. The in-projection without f_b and the gated op take
    every call; ``run`` calls the route around the layer's forward, ``orig`` sglang's own (the layer's by default)."""
    gemm = ModuleType("sglang.kernels.ops.gemm")
    gemm.kimi_k3_tiny_gemm = tiny_gemm
    monkeypatch.setitem(sys.modules, gemm.__name__, gemm)
    fa_op, op = InProjFaOp(), Op()
    monkeypatch.setattr(in_proj_api, "kimi_k3_kda_in_proj_fa", fa_op)
    monkeypatch.setattr(api, "kimi_k3_sgl_kda_verify_gated", op)
    verify.batch.forward_mode = SimpleNamespace(is_target_verify=lambda: True)
    layer = KdaLayer(
        in_proj.weights, LinearAttention(**vars(verify.layer)), KDAAttnBackend(**vars(verify.backend))
    )
    hidden_states = randn(torch.Generator().manual_seed(9), TOKENS, MODEL)
    call = SimpleNamespace(
        fa_op=fa_op, op=op, in_proj=in_proj, verify=verify, layer=layer, hidden_states=hidden_states
    )
    call.run = lambda orig=KdaLayer.forward: FORWARD(orig, layer, hidden_states, None, verify.batch, None)
    return call


def test_a_dense_chain_verify_takes_f_b_and_o_norm_into_the_gated_op(gated):
    """The in-projection leaves f_b out and hands f_a on as the forget gate; the verify runs the gated op on f_a,
    f_b_proj's weight and o_norm's weight and gate, all where the layer holds them, and sglang skips o_norm. The
    fused-decode flag is up for the forward only."""
    out = gated.run()
    assert out.shape == (1, TOKENS, HEADS, DIM) and gated.layer.normed is False
    assert not gated.in_proj.op.calls and not gated.verify.op.calls
    (projection,) = gated.fa_op.calls
    assert projection.keys() == {"x", "w_qkvg", "w_bfa"}
    ((args, call),) = gated.op.calls
    assert not args and "a" not in call
    qkvg, bfa = gated.fa_op.outputs
    f_a, gate = call["f_a"], call["gate"]
    assert f_a.shape == (TOKENS, 1, DIM) and f_a.stride(0) == BFA and f_a.data_ptr() == bfa.data_ptr()
    assert gate.shape == (TOKENS, HEADS, DIM) and gate.data_ptr() == qkvg[:, 3 * HEADS * DIM :].data_ptr()
    assert call["fb_weight"] is gated.in_proj.weights[2] and call["norm_weight"] is gated.layer.o_norm.weight
    scalars = {n: v for n, v in call.items() if not isinstance(v, torch.Tensor)}
    assert scalars == {"storage": "strided_rows", "scale": DIM**-0.5, "lower_bound": -5.0, "eps": 1e-5}
    point = GATED_CODEC.to_point(
        GATED_FAST_KEY({p.name: call.get(p.name, p.default) for p in KIMI_K3_SGL_KDA_VERIFY_GATED.api_params})
    )
    assert point.layout_variant_name == "strided_rows" and point.axes["n_tokens"] == TOKENS
    assert not gated.layer.fused_decode_ready() and not api.gated_verify_takes_f_a(gated.layer)


@pytest.mark.parametrize("declines", ["gated_op", "in_projection_without_f_b"])
def test_a_declined_gated_op_leaves_f_b_and_o_norm_to_the_layer(gated, declines):
    """Where the gated op declines, f_b runs as sglang runs it (kimi_k3_tiny_gemm on f_a) and the verify takes the
    gate as before; where the in-projection without f_b declines, kimi_k3_kda_in_proj applies f_b. sglang runs o_norm
    either way."""
    (gated.op if declines == "gated_op" else gated.fa_op).reason = FallbackReason.NOT_WARMED
    assert gated.run().shape == (1, TOKENS, HEADS, DIM) and gated.layer.normed is True
    ((_, call),) = gated.verify.op.calls
    if declines == "gated_op":
        assert len(gated.op.calls) == 1
        f_b = tiny_gemm(gated.fa_op.outputs[1][:, :DIM], gated.in_proj.weights[2])
        assert torch.equal(call["a"], f_b.unflatten(-1, (HEADS, DIM)))
    else:
        assert not gated.op.calls
        assert call["a"].data_ptr() == gated.in_proj.op.outputs[2].data_ptr()


class OddRowsFaOp(InProjFaOp):
    """kimi_k3_kda_in_proj_fa with one output's rows an odd number of elements apart (a column of a wider buffer)."""

    def __init__(self, odd):
        super().__init__()
        self.odd = odd

    def __call__(self, **kwargs):
        out = super().__call__(**kwargs)
        if not isinstance(out, FallbackReason):
            rows = dict(zip(("qkvg", "bfa"), out, strict=True))
            wider = torch.zeros(rows[self.odd].shape[0], rows[self.odd].shape[1] + 1, dtype=torch.bfloat16)
            wider[:, :-1] = rows[self.odd]
            rows[self.odd] = wider[:, :-1]
            self.outputs = out = (rows["qkvg"], rows["bfa"])
        return out


@pytest.mark.parametrize("odd", ["qkvg", "bfa"])
def test_rows_an_odd_number_apart_leave_f_b_and_o_norm_to_the_layer(gated, monkeypatch, odd):
    """The gated kernel loads the convolution input's and f_a's channels in pairs: rows of [q, k, v, g] or of
    [f_a | b] an odd number of elements apart keep the call from the gated op, f_b runs as sglang runs it and the
    verify takes the gate as before."""
    fa_op = OddRowsFaOp(odd)
    monkeypatch.setattr(in_proj_api, "kimi_k3_kda_in_proj_fa", fa_op)
    assert gated.run().shape == (1, TOKENS, HEADS, DIM) and gated.layer.normed is True
    assert not gated.op.calls
    ((_, call),) = gated.verify.op.calls
    assert call["mixed_qkv"].stride(0) == QKVG + (odd == "qkvg")
    f_b = tiny_gemm(fa_op.outputs[1][:, :DIM], gated.in_proj.weights[2])
    assert torch.equal(call["a"], f_b.unflatten(-1, (HEADS, DIM)))


# what keeps a KDA forward on sglang's own hand-offs, each named for the setup
FORWARD_STAYS_WITH_SGLANG = {
    "decode": lambda g: setattr(
        g.verify.batch, "forward_mode", SimpleNamespace(is_target_verify=lambda: False)
    ),
    # off HIP sglang folds o_norm into its own fused kernels
    "own_fused_decode": lambda g: g.layer.ready_fused_decode(),
    "low_rank_gate": lambda g: setattr(g.layer, "use_full_rank_gate", False),
    "o_norm_silu": lambda g: setattr(g.layer, "o_norm", OutputNorm(activation="silu")),
    "o_norm_bias": lambda g: setattr(g.layer, "o_norm", OutputNorm(bias=torch.zeros(DIM))),
    "o_norm_float32": lambda g: setattr(g.layer, "o_norm", OutputNorm(dtype=torch.float32)),
}


@pytest.mark.parametrize("change", FORWARD_STAYS_WITH_SGLANG.values(), ids=list(FORWARD_STAYS_WITH_SGLANG))
def test_other_kda_forwards_stay_with_sglang(gated, change):
    """sglang's forward runs as it is: its fused-decode flag as it was, no f_a handed to the verify."""
    change(gated)
    ready = gated.layer.fused_decode_ready()
    seen = gated.run(lambda layer, *args: (layer.fused_decode_ready(), api.gated_verify_takes_f_a(layer)))
    assert seen == (ready, False) and gated.layer.fused_decode_ready() == ready


# ---- lower-precision copies (k3_fp8_linear, sglang 0.5.23): the KDA in-projection merged and the MoE front


class Fp8Op:
    """kimi_k3_fp8_linear or kimi_k3_mxfp8_linear as the routes see it: x times the copy's codes (taken row-major here)
    scaled by the row's scale where the copy holds one a row, in out_dtype; or ``reason``. ``serving`` answers the
    dispatcher's verdict as ``verdict``."""

    def __init__(self):
        self.reason = self.verdict = None
        self.calls, self.outputs, self.asked = [], [], 0

    def __call__(self, x, weight, weight_scale, out_dtype=None, out=None):
        self.calls.append((x, weight, weight_scale, out_dtype))
        if self.reason is not None:
            return self.reason
        scale = weight_scale.float() if weight_scale.dim() == 1 else torch.ones(weight.shape[0])
        self.outputs.append((x.float() @ (weight.float() * scale[:, None]).T).to(out_dtype))
        return self.outputs[-1]

    def serving(self, x, *weights, out_dtype=None):
        self.asked += 1
        return self.verdict if self.verdict is not None else SimpleNamespace(misc={})


class FrontOp(Fp8Op):
    """kimi_k3_mxfp8_moe_front as the front route sees it: the router's rows against x, in out_dtype; or ``reason``."""

    def __call__(
        self, x, gate_up_weight, gate_up_scale, router_weight, latent_weight, latent_scale, out_dtype=None
    ):
        self.calls.append(
            (x, gate_up_weight, gate_up_scale, router_weight, latent_weight, latent_scale, out_dtype)
        )
        if self.reason is not None:
            return self.reason
        return (x.float() @ router_weight.float().T).to(out_dtype)


@pytest.fixture
def fp8_ops(monkeypatch):
    """The three ops the copies' routes call, each taking every call; sglang's kimi_k3_tiny_gemm (f_b)."""
    ops = SimpleNamespace(fp8=Fp8Op(), mx=Fp8Op(), front=FrontOp())
    monkeypatch.setattr(fp8_api, "kimi_k3_fp8_linear", ops.fp8)
    monkeypatch.setattr(fp8_api, "kimi_k3_mxfp8_linear", ops.mx)
    monkeypatch.setattr(fp8_api, "kimi_k3_mxfp8_moe_front", ops.front)
    gemm = ModuleType("sglang.kernels.ops.gemm")
    gemm.kimi_k3_tiny_gemm = tiny_gemm
    monkeypatch.setitem(sys.modules, gemm.__name__, gemm)
    return ops


POST_LOAD = next(
    d.route
    for d in hook.routes()
    if d.target == "sglang.srt.models.kimi_k3.KimiK3LinearForCausalLM.post_load_weights"
)
FRONT_GEMM = next(d.route for d in hook.routes() if d.target == "sglang.srt.models.kimi_k3._k3_bf16_gemm")
# a KDA layer's in-projection whose merge tiles as the MXFP8 copy holds it ([q, k, v, g] 1024 rows over [f_a | b | pad]
# 144, as at TP8: f_a 128, b 12, 4 rows of pad), and a MoE layer's merged front ([shared gate_up | router | latent])
# at a small size
COPY_QKVG, COPY_FA, COPY_B, COPY_BFA = 1024, DIM, 12, 144
GATE_UP, EXPERTS, LATENT = 32, 16, 48


class KdaModule(KimiK3DeltaAttention):
    """sglang 0.5.23's KDA layer as attach reads it: [q, k, v, g] and the [f_a | b | pad] merged at load; ``weights``
    the three (f_b's last)."""

    def __init__(self, gen, b=COPY_B, bfa_rows=COPY_BFA, **settings):
        self.weights = (
            randn(gen, COPY_QKVG, MODEL),
            randn(gen, bfa_rows, MODEL),
            randn(gen, 4 * DIM, COPY_FA),
        )
        super().__init__(self.weights, **settings)
        self.split_sizes, self._bfa_b_size = [3 * COPY_QKVG // 4, COPY_QKVG // 4], b

    def merged(self):
        """The in-projection's two weights merged as its copies hold them: [q, k, v, g] over [f_a | b | pad]."""
        return torch.cat(self.weights[:2])


class MoeModule:
    """sglang 0.5.23's MoE layer as attach and the front route read it: its merged bf16 front (``front``), which ROCm
    emits in bf16, run as one GEMM (``_eligible_for_fused_front``)."""

    def __init__(self, gen, fused_front=True):
        self.front = self._front_w = randn(gen, GATE_UP + EXPERTS + LATENT, MODEL)
        self._front_sizes = [GATE_UP, EXPERTS, LATENT]
        self._eligible_for_fused_front = fused_front

    def rebuild_front(self):
        """sglang's post-load building the merged front anew (new values, a new tensor)."""
        self.front = self._front_w = -self._front_w

    def mx_rows(self):
        """The front's rows its MXFP8 copy holds: [shared gate_up | latent down_proj], the router's left out."""
        return torch.cat([self.front[:GATE_UP], self.front[GATE_UP + EXPERTS :]])


class MlaModule:
    """An MLA layer, which holds no copy."""


def shuffled(weight, layout):
    """aiter's shuffle_weight as attach sees it: the codes as they are (the identity here), marked as its output is."""
    weight.is_shuffled = True
    return weight


@pytest.fixture
def k3_modules(in_proj, fp8_ops, monkeypatch):
    """Stand-ins of the sglang modules attach reads (its layer classes, the plain linear method) and of aiter's shuffle
    (the identity here, its mark kept)."""
    kimi_k3 = ModuleType("sglang.srt.models.kimi_k3")
    kimi_k3.KimiK3DeltaAttention, kimi_k3.KimiK3MoE = KimiK3DeltaAttention, MoeModule
    shuffle = ModuleType("aiter.ops.shuffle")
    shuffle.shuffle_weight = shuffled
    for module in (kimi_k3, shuffle):
        monkeypatch.setitem(sys.modules, module.__name__, module)


def attached(attn):
    """``attn`` after attach ran over a model of it alone: with the copies attach makes."""
    fp8_api.attach(
        SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(self_attn=attn, mlp=MlaModule())]))
    )
    return attn


@pytest.fixture
def k3_model(k3_modules):
    """sglang 0.5.23's KimiK3LinearForCausalLM as attach walks it: two KDA and two MLA layers, each with a MoE."""
    gen = torch.Generator().manual_seed(11)
    layers = [
        SimpleNamespace(self_attn=KdaModule(gen) if i % 2 == 0 else MlaModule(), mlp=MoeModule(gen))
        for i in range(4)
    ]
    return SimpleNamespace(model=SimpleNamespace(layers=layers))


def quantized(weight):
    """A bf16 weight's per-channel fp8 codes and float32 scales [N]: a row's max |w| / 448, the codes the rounded
    quotients."""
    scale = weight.float().abs().amax(dim=1) / 448
    return (weight.float() / scale[:, None]).to(torch.float8_e4m3fn), scale


def same(copy, expected, shuffled=True):
    """Whether a copy's (codes, scales) are exactly ``expected``'s, byte for byte, and its codes marked shuffled or not
    as ``shuffled`` (aiter's shuffle_weight marks its output; the dispatcher reads the layout off the tensor)."""
    return getattr(copy[0], "is_shuffled", False) is shuffled and all(
        held.dtype == want.dtype and torch.equal(held.view(torch.uint8), want.view(torch.uint8))
        for held, want in zip(copy, expected, strict=True)
    )


def rows(n, seed=3):
    return randn(torch.Generator().manual_seed(seed), n, MODEL)


@pytest.fixture
def quantizers(monkeypatch):
    """The two quantizers attach calls, each recording the weights it quantized; the fp8 one refusing a weight aiter's
    16 x 16 preshuffle cannot tile, as aiter's shuffle_weight does."""
    seen = SimpleNamespace(fp8=[], mx=[])
    fp8, mx = fp8_api.quantize, fp8_api.quantize_mx

    def quantize(weight):
        if weight.shape[0] % 16:
            raise RuntimeError(f"shuffle_weight: {weight.shape[0]} rows are not whole 16-row tiles")
        seen.fp8.append(weight)
        return fp8(weight)

    def quantize_mx(weight):
        seen.mx.append(weight)
        return mx(weight)

    monkeypatch.setattr(fp8_api, "quantize", quantize)
    monkeypatch.setattr(fp8_api, "quantize_mx", quantize_mx)
    return seen


@pytest.mark.parametrize("copy", ["fp8", "mxfp8"])
@pytest.mark.parametrize("defer_f_b", [False, True])
def test_an_in_projection_runs_from_the_merged_copy_that_serves_its_rows(
    in_proj, fp8_ops, k3_modules, monkeypatch, copy, defer_f_b
):
    """The fp8 copy up to its rows, the MXFP8 one past them: one GEMM of the step's rows (bf16 out) for [q, k, v, g |
    f_a | b | pad], whose column slices are sglang's four, f_b applied to f_a as sglang applies it (or f_a itself where
    the fused decode defers f_b), the op over the bf16 weights not called."""
    if copy == "mxfp8":
        monkeypatch.setattr(fp8_api, "MAX_ROWS", IN_ROWS - 1)
    attn = attached(KdaModule(torch.Generator().manual_seed(2)))
    qkv, beta, forget_gate, g = IN_PROJ(attn, in_proj.hidden_states, defer_f_b)
    op, other = (fp8_ops.fp8, fp8_ops.mx) if copy == "fp8" else (fp8_ops.mx, fp8_ops.fp8)
    ((x, *held, out_dtype),) = op.calls
    expected = quantized(attn.merged()) if copy == "fp8" else fp8_api.quantize_mx(attn.merged())
    assert (
        x is in_proj.hidden_states
        and same(held, expected, shuffled=copy == "fp8")
        and out_dtype == torch.bfloat16
    )
    assert not in_proj.op.calls and not other.calls
    (fused,) = op.outputs
    assert (
        torch.equal(torch.cat([qkv, g], dim=1), fused[:, :COPY_QKVG])
        and qkv.stride(0) == COPY_QKVG + COPY_BFA
    )
    assert torch.equal(beta, fused[:, COPY_QKVG + COPY_FA : COPY_QKVG + COPY_FA + COPY_B])
    f_a = fused[:, COPY_QKVG : COPY_QKVG + COPY_FA]
    assert torch.equal(forget_gate, f_a if defer_f_b else tiny_gemm(f_a, attn.weights[2]))


def past_the_copies_rows(ops, monkeypatch):
    monkeypatch.setattr(fp8_api, "MAX_ROWS", IN_ROWS - 1)
    monkeypatch.setattr(fp8_api, "MX_MAX_ROWS", IN_ROWS - 1)


# what keeps an in-projection off its copies, each named for the setup
IN_PROJ_OFF_THE_COPY = {
    "copies_decline": lambda ops, monkeypatch: [
        setattr(op, "reason", FallbackReason.NOT_WARMED) for op in (ops.fp8, ops.mx)
    ],
    "past_the_copies_rows": past_the_copies_rows,
}


@pytest.mark.parametrize("change", IN_PROJ_OFF_THE_COPY.values(), ids=list(IN_PROJ_OFF_THE_COPY))
def test_an_in_projection_its_copy_does_not_serve_runs_the_op_over_the_bf16_weights(
    in_proj, fp8_ops, k3_modules, monkeypatch, change
):
    change(fp8_ops, monkeypatch)
    attn = attached(KdaModule(torch.Generator().manual_seed(2)))
    qkv, _, forget_gate, _ = IN_PROJ(attn, in_proj.hidden_states, False)
    assert len(in_proj.op.calls) == 1 and forget_gate is in_proj.op.outputs[2]
    assert not fp8_ops.fp8.outputs and not fp8_ops.mx.outputs


def test_batch_invariant_inference_keeps_the_in_projection_off_its_copy(in_proj, fp8_ops, k3_modules):
    in_proj.sglang.batch_invariant = True
    attn = attached(KdaModule(torch.Generator().manual_seed(2)))
    assert IN_PROJ(attn, in_proj.hidden_states, False) is FallbackReason.OUT_OF_CONTRACT
    assert not fp8_ops.fp8.calls and not in_proj.op.calls


def test_a_dense_chain_verify_takes_f_a_from_the_in_projections_copy(gated, fp8_ops, k3_modules):
    """In a dense chain verify the gated op takes f_a straight from the copy's GEMM (rows [q, k, v, g | f_a | b | pad]
    apart), f_b left to it; neither in-projection op over the bf16 weights runs."""
    attached(gated.layer)
    assert gated.run().shape == (1, TOKENS, HEADS, DIM) and gated.layer.normed is False
    assert not gated.fa_op.calls and not gated.in_proj.op.calls
    ((_, call),) = gated.op.calls
    (fused,) = fp8_ops.fp8.outputs
    assert call["f_a"].stride(0) == QKVG + BFA and torch.equal(call["f_a"][:, 0], fused[:, QKVG : QKVG + DIM])


def test_the_copies_routes_take_sglangs_parameters():
    assert parameters(POST_LOAD) == [("orig", P, EMPTY), ("self", P, EMPTY)]
    # sglang 0.5.23's _k3_bf16_gemm (srt/models/kimi_k3.py)
    assert parameters(FRONT_GEMM) == [
        ("x", P, EMPTY),
        ("weight", P, EMPTY),
        ("out", P, None),
        ("out_dtype", P, None),
    ]


def front_copy(call):
    """The MXFP8 copy (codes, scales) a front op call read, from its gate_up and latent views of it."""
    _, gate_up, gate_up_scale, _, latent, latent_scale, _ = call
    assert latent.data_ptr() == gate_up.data_ptr() + gate_up.numel()
    assert latent_scale.data_ptr() == gate_up_scale.data_ptr() + gate_up_scale.numel()
    return torch.cat([gate_up, latent]), torch.cat([gate_up_scale, latent_scale])


def test_after_the_weights_load_each_projection_gets_its_copies(k3_model, fp8_ops):
    """sglang's post-load runs first; then every KDA in-projection runs from an fp8 copy (per-channel scales [N]) up to
    MAX_ROWS rows and from an MXFP8 copy past them, of [q, k, v, g] over [f_a | b | pad], split as sglang splits it;
    every MoE front from an MXFP8 copy of its gate_up and latent rows, the router left bf16."""
    ran = []
    assert POST_LOAD(lambda model: ran.append(model) or "loaded", k3_model) == "loaded" and ran == [k3_model]
    for layer in k3_model.model.layers:
        attn, moe = layer.self_attn, layer.mlp
        if isinstance(attn, KdaModule):
            for x, op, expected, shuffled in (
                (rows(8), fp8_ops.fp8, quantized(attn.merged()), True),
                (rows(fp8_api.MAX_ROWS + 1), fp8_ops.mx, fp8_api.quantize_mx(attn.merged()), False),
            ):
                qkv, beta, forget_gate, g = IN_PROJ(attn, x, True)
                assert same(op.calls[-1][1:3], expected, shuffled=shuffled)
                assert [t.shape[1] for t in (qkv, g, forget_gate, beta)] == [
                    *attn.split_sizes,
                    COPY_FA,
                    COPY_B,
                ]
        FRONT_GEMM(rows(8), moe.front)
        assert same(front_copy(fp8_ops.front.calls[-1]), fp8_api.quantize_mx(moe.mx_rows()), shuffled=False)


def test_without_a_served_schema_no_layer_holds_a_copy(k3_model, fp8_ops, quantizers):
    """Where the dispatcher serves an op at none of its rows, no layer holds that op's copies, nothing is quantized
    (the dispatcher is asked first) and their routes stay with sglang."""
    fp8_ops.fp8.verdict = fp8_ops.mx.verdict = fp8_ops.front.verdict = FallbackReason.NO_SCHEMA
    fp8_api.attach(k3_model)
    assert not quantizers.fp8 and not quantizers.mx
    for layer in k3_model.model.layers:
        assert fp8_api.in_projection(layer.self_attn, rows(8)) is None
        assert fp8_api.in_projection(layer.self_attn, rows(fp8_api.MAX_ROWS + 1)) is None
        assert FRONT_GEMM(rows(8), layer.mlp.front) is FallbackReason.OUT_OF_CONTRACT
    assert not fp8_ops.fp8.calls and not fp8_ops.mx.calls and not fp8_ops.front.calls


def test_a_second_post_load_refreshes_the_copies_in_place(k3_model, fp8_ops):
    """Captured graphs hold the copies' storage: a second post-load writes the new weights' copies into it. The front
    sglang built anew is the one served; the one it replaced goes back to sglang (no longer held)."""
    fp8_api.attach(k3_model)
    attn, moe = k3_model.model.layers[0].self_attn, k3_model.model.layers[0].mlp
    fp8_api.in_projection(attn, rows(8))
    FRONT_GEMM(rows(8), moe.front)
    held = (fp8_ops.fp8.calls[-1][1].data_ptr(), fp8_ops.front.calls[-1][1].data_ptr())
    attn.weights[0].mul_(2)
    old_front = moe.front
    moe.rebuild_front()
    fp8_api.attach(k3_model)
    assert FRONT_GEMM(rows(8), old_front) is FallbackReason.OUT_OF_CONTRACT
    fp8_api.in_projection(attn, rows(8))
    FRONT_GEMM(rows(8), moe.front)
    assert (fp8_ops.fp8.calls[-1][1].data_ptr(), fp8_ops.front.calls[-1][1].data_ptr()) == held
    assert same(fp8_ops.fp8.calls[-1][1:3], quantized(attn.merged()))
    assert same(front_copy(fp8_ops.front.calls[-1]), fp8_api.quantize_mx(moe.mx_rows()), shuffled=False)


def serves_from_a_copy(module):
    """Whether a layer's projection runs from a copy: a KDA layer's in-projection, a MoE layer's front."""
    if isinstance(module, MoeModule):
        return not isinstance(FRONT_GEMM(rows(8), module.front), FallbackReason)
    return fp8_api.in_projection(module, rows(8)) is not None


# layers attach leaves without a copy, each named for the setup
NO_COPY = {
    # sglang merges the in-projection itself (a checkpoint without a quantization config)
    "sglangs_merged_in_projection": ("self_attn", lambda gen: KdaModule(gen, merged_in_proj=True)),
    "quantized_in_projection": ("self_attn", lambda gen: KdaModule(gen, method=Fp8LinearMethod)),
    "low_rank_gate": ("self_attn", lambda gen: KdaModule(gen, full_rank_gate=False)),
    # sglang's unfused MoE (no single merged front GEMM)
    "unfused_moe": ("mlp", lambda gen: MoeModule(gen, fused_front=False)),
}


@pytest.mark.parametrize("module, make", NO_COPY.values(), ids=list(NO_COPY))
def test_other_layers_hold_no_copy(k3_model, fp8_ops, quantizers, module, make):
    setattr(k3_model.model.layers[0], module, make(torch.Generator().manual_seed(2)))
    fp8_api.attach(k3_model)
    assert not serves_from_a_copy(getattr(k3_model.model.layers[0], module))
    assert serves_from_a_copy(getattr(k3_model.model.layers[2], module))


def test_an_in_projection_its_copies_cannot_tile_gets_none(k3_model, fp8_ops, quantizers):
    """TP4's in-projection: [f_a | b] 152 rows (b 24, no pad), merged 1176 rows, not whole 16-row tiles. Neither copy
    holds it, so nothing is quantized (aiter's 16 x 16 preshuffle would refuse it) and it stays on sglang's path."""
    gen = torch.Generator().manual_seed(2)
    for layer in k3_model.model.layers[::2]:
        layer.self_attn = KdaModule(gen, b=24, bfa_rows=152)
    fp8_api.attach(k3_model)
    # the MoE fronts' MXFP8 copies alone
    assert not quantizers.fp8 and all(w.shape == (GATE_UP + LATENT, MODEL) for w in quantizers.mx)
    assert not any(serves_from_a_copy(layer.self_attn) for layer in k3_model.model.layers[::2])


def test_the_moe_front_gemm_runs_from_its_copy_in_one_launch(k3_model, fp8_ops):
    """sglang's bf16 GEMM of a MoE layer's merged front reads its MXFP8 copy through the front op, the router's bf16
    rows in the same launch, out in sglang's dtype; the op's output goes back as sglang's GEMM's."""
    fp8_api.attach(k3_model)
    moe = k3_model.model.layers[1].mlp
    x = rows(8)
    out = FRONT_GEMM(x, moe.front)
    ((call_x, _, _, router, _, _, out_dtype),) = fp8_ops.front.calls
    assert call_x is x and out_dtype == torch.bfloat16
    assert same(front_copy(fp8_ops.front.calls[0]), fp8_api.quantize_mx(moe.mx_rows()), shuffled=False)
    assert router.data_ptr() == moe.front[GATE_UP].data_ptr() and router.shape == (EXPERTS, MODEL)
    assert torch.equal(out, (x.float() @ router.float().T).to(torch.bfloat16))


# GEMMs that stay with sglang, each named for the call
GEMM_STAYS_WITH_SGLANG = {
    "another_weight": lambda moe, x: (x, moe.front.clone()),
    "past_the_copys_rows": lambda moe, x: (
        torch.zeros(fp8_api.MX_MAX_ROWS + 1, MODEL, dtype=torch.bfloat16),
        moe.front,
    ),
    "no_rows": lambda moe, x: (x[:0], moe.front),
    "rows_apart": lambda moe, x: (torch.zeros(8, MODEL + 64, dtype=torch.bfloat16)[:, :MODEL], moe.front),
}


@pytest.mark.parametrize("call", GEMM_STAYS_WITH_SGLANG.values(), ids=list(GEMM_STAYS_WITH_SGLANG))
def test_other_bf16_gemms_stay_with_sglang(k3_model, fp8_ops, call):
    fp8_api.attach(k3_model)
    x, weight = call(k3_model.model.layers[1].mlp, rows(8))
    assert FRONT_GEMM(x, weight) is FallbackReason.OUT_OF_CONTRACT and not fp8_ops.front.calls


def test_a_declined_front_goes_back_to_sglang(k3_model, fp8_ops):
    fp8_api.attach(k3_model)
    fp8_ops.front.reason = FallbackReason.NO_WORKLOAD
    assert FRONT_GEMM(rows(8), k3_model.model.layers[1].mlp.front) is FallbackReason.NO_WORKLOAD


def test_batch_invariant_inference_keeps_the_front_gemm_with_sglang(in_proj, k3_model, fp8_ops):
    """A precision chosen by the row count would make a row's front depend on its batch."""
    fp8_api.attach(k3_model)
    in_proj.sglang.batch_invariant = True
    moe = k3_model.model.layers[1].mlp
    assert FRONT_GEMM(rows(8), moe.front) is FallbackReason.OUT_OF_CONTRACT and not fp8_ops.front.calls


def test_while_exporting_the_copies_are_made_without_asking(k3_model, fp8_ops, monkeypatch):
    """AKLR_EXPORT records the calls the dispatcher is asked: attach asks nothing, so that the calls recorded are the
    model's own, and makes every copy, so that the model's calls reach the ops."""
    monkeypatch.setenv("AKLR_EXPORT", "1")
    env.reset_cache("AKLR_EXPORT")
    fp8_ops.fp8.verdict = fp8_ops.mx.verdict = fp8_ops.front.verdict = FallbackReason.NO_SCHEMA
    fp8_api.attach(k3_model)
    assert not fp8_ops.fp8.asked and not fp8_ops.mx.asked and not fp8_ops.front.asked
    attn, moe = k3_model.model.layers[0].self_attn, k3_model.model.layers[0].mlp
    assert serves_from_a_copy(attn) and serves_from_a_copy(moe)
