# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The routes of Kimi-K3's KDA on sglang's Triton backend: the prefill (TritonKDAKernel.extend, on stand-ins of
sglang 0.5.22, 0.5.23 and 1.0.0, whose extend takes the same parameters) and 1.0.0's chain verify in ReplaySSM ring
mode (KDAAttnBackend._forward_target_verify); and the KDA layer's input projection in front of them on 0.5.23 and 1.0.0
(KimiK3DeltaAttention.forward_qkvbfg_fused, its merged in-projection off); and the layer's forward in a dense chain
verify, f_b and o_norm taken into the verify (KimiK3DeltaAttention.forward). How the KDA backend's and the layer's
calls map onto the ops and which calls stay with sglang. Last, on sglang 1.0.0, the fp8 copies of the merged
in-projection and of the MoE front (kimi_k3_fp8_linear): made after the weights load, read by the in-projection and
by KimiK3MoE._fused_front."""

import functools
import inspect
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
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
# a row of sglang's [f_a | b] projection at this head count (f_a, b, the pad to 8): beta is a column slice of it
BFA = DIM + HEADS + 6

# sglang 0.5.22's, 0.5.23's and 1.0.0's TritonKDAKernel.extend (srt/layers/attention/linear/kernels/kda_triton.py)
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


# ---- chain verify (sglang 1.0.0, ReplaySSM ring mode)

VERIFY_TARGET = "sglang.srt.layers.attention.linear.kda_backend.KDAAttnBackend._forward_target_verify"
(VERIFY,) = (declared.route for declared in hook.routes() if declared.target == VERIFY_TARGET)
# sglang 1.0.0's KDAAttnBackend._forward_target_verify (srt/layers/attention/linear/kda_backend.py)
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


def spec_info(draft_token_num=STEPS):
    return SimpleNamespace(draft_token_num=draft_token_num)


@pytest.fixture
def verify(monkeypatch):
    """A dense chain verify as sglang 1.0.0's KDA backend's forward_extend hands it over under
    --enable-linear-replayssm-spec, off gfx950 (no HIP chain verify of sglang's own): the layer, its cache (the state
    pool's, its ring a slot's) with the rings and no per-step snapshots, the metadata of chains, and the projections, the convolution input and beta column slices of the fused in-projection's output,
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
        req_to_token_pool=SimpleNamespace(size=POOL),
        state_layer_cache={layer.layer_id: cache}.__getitem__,
        state_pool=SimpleNamespace(replayssm_request_ring=False),
        verify_intermediate_state_indices=torch.arange(POOL, dtype=torch.int32),
        accept_lens_pool=None,
        _hip_chain_verify_fn=None,
    )
    call = SimpleNamespace(
        sglang=sglang,
        op=op,
        backend=backend,
        layer=layer,
        cache=cache,
        metadata=metadata,
        batch=SimpleNamespace(
            spec_info=spec_info(), ragged_verify_layout=None, req_pool_indices=torch.tensor([3, 0])
        ),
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
    "ragged": changed(batch__ragged_verify_layout=object()),
    # a ring of the request's own rows (unified memory, host-only checkpoints), not the slot's
    "request_scoped_ring": changed(backend__state_pool=SimpleNamespace(replayssm_request_ring=True)),
    # gfx950: sglang's own one-kernel chain verify (kda_chain_verify_gfx950) goes first, the op is timed against the
    # Triton kernels
    "sglangs_hip_chain_verify": changed(backend___hip_chain_verify_fn=lambda *args, **kwargs: None),
    "no_tokens": changed(
        mixed_qkv=torch.zeros(0, CONV, dtype=torch.bfloat16),
        a=torch.zeros(0, HEADS * DIM, dtype=torch.bfloat16),
        b=torch.zeros(0, HEADS, dtype=torch.bfloat16),
    ),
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


# ---- the input projection (sglang 0.5.23 and 1.0.0, its merged in-projection off)

IN_PROJ_TARGET = "sglang.srt.models.kimi_k3.KimiK3DeltaAttention.forward_qkvbfg_fused"
(IN_PROJ,) = (declared.route for declared in hook.routes() if declared.target == IN_PROJ_TARGET)
# sglang 0.5.23's and 1.0.0's KimiK3DeltaAttention.forward_qkvbfg_fused (srt/models/kimi_k3.py)
SGLANG_FORWARD_QKVBFG_FUSED = [("self", P, EMPTY), ("hidden_states", P, EMPTY), ("defer_f_b", P, False)]

# the layer at this head count: its hidden size, the rows a verify step hands it and the [f_a | b] side stream's row
# limit; the [q, k, v | g] columns of the in-projection and the forget gate's (the merged [f_a | b] weight has BFA rows)
MODEL, IN_ROWS, SIDE_STREAM_ROWS, MERGED_IN_PROJ_ROWS = 256, 5, 8, 256
QKVG, FORGET = 4 * HEADS * DIM, HEADS * DIM
IN_PROJ_CODEC = FastKeyCodec.from_contract(KIMI_K3_KDA_IN_PROJ)
IN_PROJ_FAST_KEY = FastKeyFnGenerator(IN_PROJ_CODEC, torch.device("cpu")).generate()


class UnquantizedLinearMethod:
    """sglang's plain linear method: the route takes a projection whose method is exactly this one."""

    def apply(self, layer, x, bias=None):
        return (x.float() @ layer.weight.float().T).to(torch.bfloat16)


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
        # sglang 1.0.0 on gfx950: the whole in-projection merged into one weight, up to its token limit
        self._qkvgbfa_sizes = [3 * HEADS * DIM, HEADS * DIM, DIM, HEADS, 6] if merged_in_proj else None
        self._qkvgbfa_layer = SimpleNamespace(weight=torch.cat([w_qkvg, w_bfa])) if merged_in_proj else None
        self._qkvgbfa_bs_limit = MERGED_IN_PROJ_ROWS
        self._bfa_alt_stream, self._bfa_bs_limit = side_stream, SIDE_STREAM_ROWS

    def limit_merged_rows(self, rows):
        """sglang's token limit of the merged in-projection (SGLANG_ROCM_K3_FUSE_KDA_INPROJ_MAX_TOKENS)."""
        self._qkvgbfa_bs_limit = rows

    @property
    def merged_weight(self):
        return self._qkvgbfa_layer.weight

    def hold_mxfp8_copy(self, copy):
        """The merged in-projection's MXFP8 copy, as the fp8 plugin's attach leaves it on the merged layer."""
        self._qkvgbfa_layer = SimpleNamespace(weight=self.merged_weight, _aklr_mxfp8_linear=copy)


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


# ---- f_b and o_norm in the verify (sglang 1.0.0, a dense chain verify)

FORWARD_TARGET = "sglang.srt.models.kimi_k3.KimiK3DeltaAttention.forward"
(FORWARD,) = (declared.route for declared in hook.routes() if declared.target == FORWARD_TARGET)
# sglang's own call first (an around route), then sglang 1.0.0's KimiK3DeltaAttention.forward (srt/models/kimi_k3.py)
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

    def use_hip_chain_verify(self):
        """sglang 1.0.0's own gfx950 chain verify ahead of its Triton kernel (here one no call may reach)."""
        self._hip_chain_verify_fn = unasked()


class KdaLayer(KimiK3DeltaAttention):
    """sglang 1.0.0's KDA layer on HIP (its fused-decode flag down), its forward in a target verify as sglang's as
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

    def merge_in_projection(self, w_qkvg, w_bfa):
        """sglang 1.0.0's whole in-projection in one weight; its stand-in linear layer."""
        self._qkvgbfa_sizes = [3 * HEADS * DIM, HEADS * DIM, DIM, HEADS, 6]
        self._qkvgbfa_layer = SimpleNamespace(weight=torch.cat([w_qkvg, w_bfa]))
        return self._qkvgbfa_layer

    def hold_fp8_copy(self, copy):
        """The merged in-projection's fp8 copy, as the fp8 plugin's attach leaves it."""
        self._aklr_fp8_in_proj = copy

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
    call = SimpleNamespace(fa_op=fa_op, op=op, in_proj=in_proj, verify=verify, layer=layer)
    call.run = lambda orig=KdaLayer.forward: FORWARD(orig, layer, hidden_states, None, verify.batch, None)
    call.run.hidden_states = hidden_states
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


def on_sglang_1_0(gated, monkeypatch, gfx950=True):
    """The gated forward as on sglang 1.0.0's ROCm, gfx950 unless ``gfx950`` is False: the whole in-projection merged
    into one weight (its GEMM is sglang's: ``gated.merged`` its layer), and the backend's own gfx950 chain verify
    ahead of its Triton kernel; f_b where sglang applies it, AITER's tuned GEMM on gfx950, recorded."""
    w_qkvg, w_bfa, _ = gated.in_proj.weights
    gated.merged = gated.layer.merge_in_projection(w_qkvg, w_bfa)
    gated.layer.backend.use_hip_chain_verify()
    kimi_k3 = KimiK3Models(gfx950=gfx950)
    monkeypatch.setitem(sys.modules, kimi_k3.__name__, kimi_k3)
    hip = ModuleType("sglang.srt.models.kimi_k3_amd.kimi_k3_hip")
    hip.calls = []
    hip.kda_f_b_gemm_hip = lambda f_a, w: hip.calls.append((f_a, w)) or tiny_gemm(f_a, w)
    monkeypatch.setitem(sys.modules, hip.__name__, hip)
    return hip


def test_on_sglang_1_0_the_gated_op_takes_the_merged_in_projections_f_a_past_its_gfx950_verify(
    gated, monkeypatch
):
    """sglang 1.0.0's merged in-projection runs as sglang runs it with f_b deferred: one GEMM, f_a its column slice
    handed on as the forget gate; the gated op stands in for the gfx950 chain verify and f_b and o_norm, its baseline,
    and sglang skips o_norm."""
    hip = on_sglang_1_0(gated, monkeypatch)
    out = gated.run()
    assert out.shape == (1, TOKENS, HEADS, DIM) and gated.layer.normed is False
    assert (
        not gated.fa_op.calls and not gated.in_proj.op.calls and not gated.verify.op.calls and not hip.calls
    )
    ((_, call),) = gated.op.calls
    row = QKVG + BFA
    f_a, gate, qkv = call["f_a"], call["gate"], call["mixed_qkv"]
    assert f_a.shape == (TOKENS, 1, DIM) and f_a.stride(0) == row
    assert gate.data_ptr() == qkv.data_ptr() + 3 * HEADS * DIM * 2 and gate.stride(0) == row
    assert f_a.data_ptr() == qkv.data_ptr() + QKVG * 2 and qkv.stride(0) == row
    merged = UnquantizedLinearMethod().apply(gated.merged, gated.run.hidden_states)
    assert torch.equal(f_a[:, 0], merged[:, QKVG : QKVG + DIM])


@pytest.mark.parametrize("gfx950", [True, False], ids=["gfx950", "other_rocm"])
def test_on_sglang_1_0_a_declined_gated_op_applies_f_b_as_sglang_does(gated, monkeypatch, gfx950):
    """Where the gated op declines on sglang 1.0.0, f_b runs as its merged in-projection runs it: AITER's tuned GEMM
    on f_a in place on gfx950, kimi_k3_tiny_gemm on any other ROCm device. The plain verify leaves the chain to
    sglang; sglang runs o_norm."""
    hip = on_sglang_1_0(gated, monkeypatch, gfx950=gfx950)
    gated.op.reason = FallbackReason.NOT_WARMED
    assert gated.run() is FallbackReason.OUT_OF_CONTRACT and gated.layer.normed is True
    assert len(gated.op.calls) == 1 and not gated.verify.op.calls
    if not gfx950:
        assert not hip.calls
        return
    ((f_a, weight),) = hip.calls
    assert f_a.data_ptr() == gated.op.calls[0][1]["f_a"].data_ptr() and weight is gated.in_proj.weights[2]


class PaddedVerifyBackend(KDAAttnBackend):
    """sglang 1.0.0's KDA backend in a target verify with its route installed: forward_extend cuts the MoE token
    padding (rows past the step's whole verify chains) off the projections, then _forward_target_verify runs the
    route, else sglang's own verify, which here records the gate it reads (``sglang_gates``) and returns zeros; zero
    rows for the padding are put back after the verify."""

    def forward_extend(self, layer, forward_batch, mixed_qkv, a, b):
        rows = (self.forward_metadata.query_start_loc.shape[0] - 1) * forward_batch.spec_info.draft_token_num
        out = self._forward_target_verify(layer, forward_batch, mixed_qkv[:rows], a[:, :rows], b[:, :rows])
        padding = out.new_zeros((1, mixed_qkv.shape[0] - rows) + tuple(out.shape[2:]))
        return torch.cat((out, padding), dim=1)

    def _forward_target_verify(self, layer, forward_batch, mixed_qkv, a, b):
        out = VERIFY(self, layer, forward_batch, mixed_qkv, a, b)
        if not isinstance(out, FallbackReason):
            return out
        self.sglang_gates.append(a)
        return mixed_qkv.new_zeros(1, mixed_qkv.shape[0], HEADS, DIM)


def forward_cutting_padding(
    layer, hidden_states, positions, forward_batch, zero_allocator, offered_rows=None
):
    """sglang 1.0.0's KimiK3DeltaAttention.forward on HIP up to the verify, which goes through the layer's
    PaddedVerifyBackend: o_norm's gate offered (its first ``offered_rows`` where given), o_norm where the verify did
    not consume it (``normed``)."""
    qkv, beta, forget_gate, g = IN_PROJ(layer, hidden_states, False)
    offered = layer.fused_decode_ready()
    if offered:
        layer.attn.offer(g[:offered_rows])
    a = forget_gate.unflatten(-1, (-1, DIM)).unsqueeze(0)
    out = layer.backend.forward_extend(layer.attn, forward_batch, qkv, a, beta.unsqueeze(0))
    layer.normed = not (offered and layer.attn.withdraw())
    return out


def test_on_sglang_1_0_a_verify_cut_from_the_moe_padding_takes_the_gated_op_on_its_rows(gated, monkeypatch):
    """sglang's forward_extend cuts the MoE token padding off a verify step's rows and puts zero rows back after the
    verify, which o_norm leaves zero: the gated op takes the leading rows of f_a and of o_norm's gate, and sglang
    skips o_norm."""
    hip = on_sglang_1_0(gated, monkeypatch)
    gated.layer.backend = PaddedVerifyBackend(**vars(gated.layer.backend), sglang_gates=[])
    padded = randn(torch.Generator().manual_seed(11), TOKENS + 2, MODEL)
    out = FORWARD(forward_cutting_padding, gated.layer, padded, None, gated.verify.batch, None)
    assert out.shape == (1, TOKENS + 2, HEADS, DIM) and gated.layer.normed is False
    assert not hip.calls and not gated.layer.backend.sglang_gates
    ((_, call),) = gated.op.calls
    merged = UnquantizedLinearMethod().apply(gated.merged, padded)
    assert torch.equal(call["f_a"][:, 0], merged[:TOKENS, QKVG : QKVG + DIM])
    gate = merged[:TOKENS, 3 * HEADS * DIM : 4 * HEADS * DIM]
    assert torch.equal(call["gate"], gate.unflatten(-1, (HEADS, DIM)))


def test_on_sglang_1_0_verify_rows_cut_from_the_moe_padding_take_f_b_of_their_f_a(gated, monkeypatch):
    """Where the gated op declines a verify cut from the MoE token padding, the rows left get f_b of their f_a as
    sglang's merged branch applies it (AITER's tuned GEMM on gfx950), never f_a as their forget gate; sglang runs
    o_norm."""
    hip = on_sglang_1_0(gated, monkeypatch)
    gated.op.reason = FallbackReason.NOT_WARMED
    gated.layer.backend = PaddedVerifyBackend(**vars(gated.layer.backend), sglang_gates=[])
    padded = randn(torch.Generator().manual_seed(11), TOKENS + 2, MODEL)
    out = FORWARD(forward_cutting_padding, gated.layer, padded, None, gated.verify.batch, None)
    assert out.shape == (1, TOKENS + 2, HEADS, DIM) and gated.layer.normed is True
    assert len(gated.op.calls) == 1
    merged = UnquantizedLinearMethod().apply(gated.merged, padded)
    f_b = tiny_gemm(merged[:TOKENS, QKVG : QKVG + DIM], gated.in_proj.weights[2])
    (gate,) = gated.layer.backend.sglang_gates
    assert torch.equal(gate, f_b.unflatten(-1, (HEADS, DIM)).unsqueeze(0))
    ((f_a, weight),) = hip.calls
    assert f_a.shape == (TOKENS, DIM) and weight is gated.in_proj.weights[2]


@pytest.mark.parametrize(
    "offered_rows", [TOKENS, TOKENS + 1], ids=["the_verify_rows", "short_of_the_padding"]
)
def test_on_sglang_1_0_an_offered_gate_of_other_rows_than_the_padded_step_is_not_the_gated_ops(
    gated, monkeypatch, offered_rows
):
    """Only o_norm's gate of the padded step's rows is the gate the gated op takes the verify's leading rows of."""
    on_sglang_1_0(gated, monkeypatch)
    gated.layer.backend = PaddedVerifyBackend(**vars(gated.layer.backend), sglang_gates=[])
    padded = randn(torch.Generator().manual_seed(11), TOKENS + 2, MODEL)
    forward = functools.partial(forward_cutting_padding, offered_rows=offered_rows)
    out = FORWARD(forward, gated.layer, padded, None, gated.verify.batch, None)
    assert out.shape == (1, TOKENS + 2, HEADS, DIM) and gated.layer.normed is True
    assert not gated.op.calls and len(gated.layer.backend.sglang_gates) == 1


def test_on_sglang_1_0_a_verify_of_padding_rows_only_is_sglangs(gated, monkeypatch):
    """Rows short of a whole verify chain are all MoE token padding: sglang's forward_extend cuts every one off and its
    own verify returns no rows at once, zero rows put back for the padding; the route launches no f_b and no gated op
    for them, and sglang runs o_norm."""
    hip = on_sglang_1_0(gated, monkeypatch)
    gated.verify.metadata.query_start_loc = torch.zeros(1, dtype=torch.int32)
    gated.layer.backend = PaddedVerifyBackend(**vars(gated.layer.backend), sglang_gates=[])
    padding = randn(torch.Generator().manual_seed(12), STEPS - 1, MODEL)
    out = FORWARD(forward_cutting_padding, gated.layer, padding, None, gated.verify.batch, None)
    assert out.shape == (1, STEPS - 1, HEADS, DIM) and not out.any() and gated.layer.normed is True
    (gate,) = gated.layer.backend.sglang_gates
    assert gate.numel() == 0 and not hip.calls and not gated.op.calls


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


# ---- kimi_k3_fp8_linear: the fp8 copies of sglang 1.0.0's merged in-projection and MoE front


class Fp8Op:
    """kimi_k3_fp8_linear as the routes see it: the product of x and the copy's codes (taken row-major here) scaled
    by row, in out_dtype (into ``out`` where given); or ``reason``. ``serving`` answers the dispatcher's verdict as
    ``verdict``."""

    def __init__(self):
        self.reason, self.verdict, self.calls = None, None, []

    def __call__(self, x, weight, weight_scale, out_dtype=None, out=None):
        self.calls.append((x, weight, weight_scale, out_dtype))
        if self.reason is not None:
            return self.reason
        y = (x.float() @ (weight.float() * weight_scale[:, None]).T).to(out_dtype)
        return y if out is None else out.copy_(y)

    def serving(self, x, weight, weight_scale, out_dtype=None):
        return self.verdict if self.verdict is not None else SimpleNamespace(misc={})


class Fp8FrontOp:
    """kimi_k3_fp8_moe_front as the front route sees it: the merged front of the copies' blocks and the router's rows
    in float32; or ``reason``. ``serving`` answers as ``verdict``."""

    def __init__(self):
        self.reason = self.verdict = None
        self.calls = []

    def __call__(self, x, gate_up_weight, gate_up_scale, router_weight, latent_weight, latent_scale):
        self.calls.append((x, gate_up_weight, gate_up_scale, router_weight, latent_weight, latent_scale))
        if self.reason is not None:
            return self.reason
        blocks = (
            gate_up_weight.float() * gate_up_scale[:, None],
            router_weight.float(),
            latent_weight.float() * latent_scale[:, None],
        )
        return torch.cat([x.float() @ w.T for w in blocks], dim=1)

    def serving(self, x, *weights):
        return self.verdict if self.verdict is not None else SimpleNamespace(misc={})


@pytest.fixture
def fp8_op(monkeypatch):
    op = Fp8Op()
    monkeypatch.setattr(fp8_api, "kimi_k3_fp8_linear", op)
    op.front = Fp8FrontOp()
    monkeypatch.setattr(fp8_api, "kimi_k3_fp8_moe_front", op.front)
    return op


def copy_of(weight):
    """A stand-in fp8 copy: the weight's own values as the codes, every scale 1."""
    return weight.float(), torch.ones(weight.shape[0])


def test_on_sglang_1_0_the_merged_in_projection_reads_its_fp8_copy(gated, monkeypatch, fp8_op):
    """Where the layer holds the copy, the merged in-projection's GEMM is kimi_k3_fp8_linear's on the step's rows (bf16
    out); f_a, [q, k, v, g] and b are its column slices as from sglang's GEMM."""
    on_sglang_1_0(gated, monkeypatch)
    copy = copy_of(gated.merged.weight)
    gated.layer.hold_fp8_copy(copy)
    assert gated.run().shape == (1, TOKENS, HEADS, DIM)
    ((x, weight, scale, out_dtype),) = fp8_op.calls
    assert x is gated.run.hidden_states and out_dtype == torch.bfloat16
    assert (weight, scale) == copy
    ((_, call),) = gated.op.calls
    merged = UnquantizedLinearMethod().apply(gated.merged, gated.run.hidden_states)
    assert torch.equal(call["f_a"][:, 0], merged[:, QKVG : QKVG + DIM])


@pytest.mark.parametrize("why", ["declined", "past_its_rows"])
def test_on_sglang_1_0_an_in_projection_the_copy_does_not_serve_is_sglangs_gemm(
    gated, monkeypatch, fp8_op, why
):
    """A declined op, or rows past the copies' limit, leave the merged in-projection to sglang's GEMM."""
    on_sglang_1_0(gated, monkeypatch)
    gated.layer.hold_fp8_copy(copy_of(gated.merged.weight))
    if why == "declined":
        fp8_op.reason = FallbackReason.NOT_MEASURED
    else:
        monkeypatch.setattr(fp8_api, "MAX_ROWS", TOKENS - 1)
    assert gated.run().shape == (1, TOKENS, HEADS, DIM)
    assert len(fp8_op.calls) == (why == "declined")
    ((_, call),) = gated.op.calls
    merged = UnquantizedLinearMethod().apply(gated.merged, gated.run.hidden_states)
    assert torch.equal(call["f_a"][:, 0], merged[:, QKVG : QKVG + DIM])


FRONT = next(d.route for d in hook.routes() if d.target == "sglang.srt.models.kimi_k3.KimiK3MoE._fused_front")
POST_LOAD = next(
    d.route
    for d in hook.routes()
    if d.target == "sglang.srt.models.kimi_k3.KimiK3LinearForCausalLM.post_load_weights"
)
LINEAR = "sglang.srt.layers.quantization.unquant.UnquantizedLinearMethod"
APPLY = next(d.route for d in hook.routes() if d.target == f"{LINEAR}.apply")
APPLY_INTO = next(d.route for d in hook.routes() if d.target == f"{LINEAR}.apply_into")
# a MoE layer's merged front at a small size: [shared gate_up | router | latent down_proj] rows
GATE_UP, EXPERTS, LATENT = 32, 16, 64
# the merged in-projection's rows ([q, k, v, g | f_a | b] padded to 8 rows) at a size aiter's 16 x 16 shuffle tiles,
# as sglang's 6288 at TP8 do
IN_PROJ_ROWS = QKVG + BFA + 8


# an attention o_proj at a small size: the hidden size out of the heads' width
O_PROJ_IN = 64


def o_proj(gen, width=O_PROJ_IN):
    """sglang's plain bf16 linear (a RowParallelLinear, a ReplicatedLinear) as attach reads it."""
    return SimpleNamespace(weight=randn(gen, MODEL, width), quant_method=UnquantizedLinearMethod(), bias=None)


class KimiK3MoE:
    """sglang 1.0.0's MoE layer as the front route and attach read it: its merged bf16 front in float32
    (``front_weight``) and its latent up-projection (latent rows back to the hidden size)."""

    def __init__(self, gen):
        self._front_w = randn(gen, GATE_UP + EXPERTS + LATENT, MODEL)
        self._front_sizes = [GATE_UP, EXPERTS, LATENT]
        self._front_fp32, self._moe_front_needs_dense_bf16 = True, True
        self.routed_expert_up_proj = o_proj(gen, LATENT)

    @property
    def front_weight(self):
        return self._front_w

    def fp8_rows(self):
        """The front's rows an fp8 copy holds: [shared gate_up | latent down_proj], the router's left out."""
        return torch.cat([self._front_w[:GATE_UP], self._front_w[GATE_UP + EXPERTS :]])


class KdaAttention:
    """sglang 1.0.0's KDA layer as attach reads it: its merged in-projection's stand-in layer and its o_proj."""

    def __init__(self, gen):
        self._qkvgbfa_layer = SimpleNamespace(weight=randn(gen, IN_PROJ_ROWS, MODEL))
        self.o_proj = o_proj(gen)

    @property
    def in_projection_weight(self):
        return self._qkvgbfa_layer.weight

    @property
    def in_projection_layer(self):
        return self._qkvgbfa_layer

    def use_in_projection_weight(self, weight):
        """Another merged in-projection weight (its stand-in layer anew)."""
        self._qkvgbfa_layer = SimpleNamespace(weight=weight)


class MlaAttention:
    """sglang 1.0.0's MLA layer as attach reads it: its o_proj."""

    def __init__(self, gen):
        self.o_proj = o_proj(gen)


class KimiK3Models(ModuleType):
    """sglang.srt.models.kimi_k3 as the fp8 plugin and the KDA route read it: its layer classes, its HIP flags (gfx950
    unless ``gfx950`` is False) and its bf16 GEMM, whose weights are recorded in ``gemms``."""

    def __init__(self, gfx950=True):
        super().__init__("sglang.srt.models.kimi_k3")
        self._is_gfx95 = gfx950
        self.KimiK3DeltaAttention, self.KimiK3MLAAttention, self.KimiK3MoE = (
            KdaAttention,
            MlaAttention,
            KimiK3MoE,
        )
        self.gemms, self._is_hip, self._aiter_k3_opt = [], True, True

    def _k3_bf16_gemm(self, x, w, out=None, out_dtype=None):
        self.gemms.append(w)
        return (x.float() @ w.float().T).to(out_dtype)


def shuffled(weight, layout):
    """aiter's shuffle_weight as attach sees it: whole tiles only (16 rows, 32 fp8 columns), the codes as they are
    (the identity here), marked as its output is."""
    assert weight.shape[0] % 16 == 0 and weight.shape[1] % 32 == 0
    weight.is_shuffled = True
    return weight


@pytest.fixture
def k3_model(monkeypatch, fp8_op):
    """sglang 1.0.0's KimiK3LinearForCausalLM as attach walks it, two KDA layers, two MLA layers and four MoE layers,
    on stand-ins of the sglang modules (its layer classes, bf16 GEMM and plain linear method, its batch-invariant and
    deterministic switches, both off: ``modes``) and of aiter's shuffle (the identity here, its mark kept)."""
    kimi_k3 = KimiK3Models()
    shuffle = ModuleType("aiter.ops.shuffle")
    shuffle.shuffle_weight = shuffled
    unquant = ModuleType("sglang.srt.layers.quantization.unquant")
    unquant.UnquantizedLinearMethod = UnquantizedLinearMethod
    modes = SimpleNamespace(batch_invariant=False, deterministic=False)
    invariant = ModuleType("sglang.srt.batch_invariant_ops")
    invariant.is_batch_invariant_mode_enabled = lambda: modes.batch_invariant
    context = ModuleType("sglang.srt.runtime_context")
    context.get_exec = lambda: SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=modes.deterministic)
    )
    for module in (kimi_k3, shuffle, unquant, invariant, context):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    gen = torch.Generator().manual_seed(11)
    layers = [
        SimpleNamespace(self_attn=KdaAttention(gen) if i % 2 == 0 else MlaAttention(gen), mlp=KimiK3MoE(gen))
        for i in range(4)
    ]
    return SimpleNamespace(model=SimpleNamespace(layers=layers), sglang=kimi_k3, modes=modes)


def quantized(weight):
    """A bf16 weight's per-channel fp8 codes and float32 scales [N]: a row's max |w| / 448, the codes the rounded
    quotients."""
    scale = weight.float().abs().amax(dim=1) / 448
    return (weight.float() / scale[:, None]).to(torch.float8_e4m3fn), scale


def same(copy, expected):
    """Whether an fp8 copy's (codes, scales) are exactly ``expected``'s."""
    (codes, scale), (want_codes, want_scale) = copy, expected
    return (
        codes.dtype == torch.float8_e4m3fn
        and torch.equal(codes.view(torch.uint8), want_codes.view(torch.uint8))
        and torch.equal(scale, want_scale)
    )


def front_copy(moe, fp8_op):
    """The fp8 copy the front route reads for ``moe``, from one call: (gate_up codes, gate_up scales, router rows,
    latent codes, latent scales)."""
    n = len(fp8_op.front.calls)
    FRONT(moe, randn(torch.Generator().manual_seed(3), 8, MODEL))
    return fp8_op.front.calls[n][1:]


def linear_copy(layer, width, fp8_op):
    """The fp8 copy the plain linear route reads for ``layer``, from one call: (codes, scales)."""
    n = len(fp8_op.calls)
    APPLY(UnquantizedLinearMethod(), layer, randn(torch.Generator().manual_seed(4), 8, width))
    return fp8_op.calls[n][1:3]


def in_projection_copy(attn, fp8_op):
    """The fp8 copy kda_in_proj's route reads for ``attn``, from one call: (codes, scales)."""
    n = len(fp8_op.calls)
    fp8_api.in_projection(attn, randn(torch.Generator().manual_seed(5), 8, MODEL))
    return fp8_op.calls[n][1:3]


def test_the_fp8_routes_take_sglangs_parameters():
    assert parameters(FRONT) == [("self", P, EMPTY), ("hidden_states", P, EMPTY), ("cast_routed", P, True)]
    assert parameters(APPLY) == [("self", P, EMPTY), ("layer", P, EMPTY), ("x", P, EMPTY), ("bias", P, None)]
    assert parameters(APPLY_INTO) == [
        ("self", P, EMPTY), ("layer", P, EMPTY), ("x", P, EMPTY), ("output", P, EMPTY), ("bias", P, None)
    ]  # fmt: skip
    assert parameters(POST_LOAD) == [("orig", P, EMPTY), ("self", P, EMPTY)]


def test_after_the_weights_load_each_projection_gets_its_per_channel_fp8_copy(k3_model, fp8_op):
    """sglang's post-load runs first; then the routes read per-channel fp8 copies of every merged in-projection, every
    MoE front without its router and every latent up-projection: float8_e4m3fn codes and float32 scales [N], a row's
    max |w| / 448, the codes the rounded quotients."""
    ran = []
    assert POST_LOAD(lambda model: ran.append(model) or "loaded", k3_model) == "loaded" and ran == [k3_model]
    for layer in k3_model.model.layers:
        gate_up, gate_up_scale, _, latent, latent_scale = front_copy(layer.mlp, fp8_op)
        codes = torch.cat([gate_up.view(torch.uint8), latent.view(torch.uint8)]).view(torch.float8_e4m3fn)
        assert same((codes, torch.cat([gate_up_scale, latent_scale])), quantized(layer.mlp.fp8_rows()))
        # the dispatcher reads each copy's layout off the copy the op is handed: preshuffled but for the front's
        assert not getattr(gate_up, "is_shuffled", False) and not getattr(latent, "is_shuffled", False)
        up = layer.mlp.routed_expert_up_proj
        copy = linear_copy(up, LATENT, fp8_op)
        assert same(copy, quantized(up.weight)) and copy[0].is_shuffled is True
        if isinstance(layer.self_attn, KdaAttention):
            copy = in_projection_copy(layer.self_attn, fp8_op)
            assert same(copy, quantized(layer.self_attn.in_projection_weight)) and copy[0].is_shuffled is True


def test_without_a_served_schema_no_layer_holds_a_copy(k3_model, fp8_op):
    """Where the dispatcher serves the ops at none of the probe rows, the server holds no fp8 copy: every route hands
    its call back to sglang."""
    fp8_op.verdict = fp8_op.front.verdict = FallbackReason.NO_SCHEMA
    fp8_api.attach(k3_model)
    x = randn(torch.Generator().manual_seed(3), 8, MODEL)
    for layer in k3_model.model.layers:
        assert FRONT(layer.mlp, x) is FallbackReason.OUT_OF_CONTRACT
        assert (
            APPLY(UnquantizedLinearMethod(), layer.mlp.routed_expert_up_proj, x[:, :LATENT])
            is FallbackReason.OUT_OF_CONTRACT
        )
        if isinstance(layer.self_attn, KdaAttention):
            assert fp8_api.in_projection(layer.self_attn, x) is None
    assert not fp8_op.calls and not fp8_op.front.calls


def test_a_copy_is_made_where_its_op_serves_any_row_count(k3_model, fp8_op):
    """The dispatcher matches a workload's rows exactly: a schema of 72 rows alone (the latent up-projection's at a
    concurrency-9 verify step) is enough for the copy."""
    served = SimpleNamespace(misc={})
    fp8_op.serving = lambda x, *weights, **params: served if x.shape[0] == 72 else FallbackReason.NO_SCHEMA
    fp8_op.front.verdict = FallbackReason.NO_SCHEMA
    fp8_api.attach(k3_model)
    up = k3_model.model.layers[1].mlp.routed_expert_up_proj
    assert same(linear_copy(up, LATENT, fp8_op), quantized(up.weight))


def test_a_projection_aiters_shuffle_does_not_tile_holds_no_fp8_copy(k3_model, fp8_op):
    """aiter's 16 x 16 shuffle takes whole tiles: a merged in-projection whose rows sglang pads to 8 only (12440 at
    TP4) holds no fp8 copy, and the load goes on, the other projections' copies made."""
    kda = [layer.self_attn for layer in k3_model.model.layers if isinstance(layer.self_attn, KdaAttention)]
    for attn in kda:
        attn.use_in_projection_weight(randn(torch.Generator().manual_seed(6), QKVG + BFA, MODEL))
    fp8_api.attach(k3_model)
    x = randn(torch.Generator().manual_seed(5), 8, MODEL)
    assert all(fp8_api.in_projection(attn, x) is None for attn in kda) and not fp8_op.calls
    up = k3_model.model.layers[1].mlp.routed_expert_up_proj
    assert same(linear_copy(up, LATENT, fp8_op), quantized(up.weight))


def test_a_second_post_load_refreshes_the_copies_in_place(k3_model, fp8_op):
    """Captured graphs hold the copies' storage: a later post-load writes the new weights' codes into it."""
    fp8_api.attach(k3_model)
    moe = k3_model.model.layers[0].mlp
    held = front_copy(moe, fp8_op)
    moe.front_weight.mul_(2)
    fp8_api.attach(k3_model)
    now = front_copy(moe, fp8_op)
    assert all(a.data_ptr() == b.data_ptr() for a, b in zip(held, now))
    assert torch.equal(torch.cat([now[1], now[4]]), quantized(moe.fp8_rows())[1])


def test_the_ops_aklr_disable_turns_off_quantize_nothing_and_hold_no_copy(k3_model, fp8_op, monkeypatch):
    """AKLR_DISABLE with the four contracts' ids: no weight is quantized, not even to probe the dispatcher, and no
    layer holds a copy."""
    monkeypatch.setenv(
        "AKLR_DISABLE",
        "kimi_k3_fp8_linear@1.0,kimi_k3_fp8_moe_front@1.0,kimi_k3_mxfp8_linear@1.0,kimi_k3_mxfp8_moe_front@1.0",
    )
    quantized = []
    monkeypatch.setattr(fp8_api, "quantize", lambda *args, **kwargs: quantized.append(args))
    monkeypatch.setattr(fp8_api, "quantize_mx", lambda *args, **kwargs: quantized.append(args))
    fp8_api.attach(k3_model)
    x = randn(torch.Generator().manual_seed(3), 8, MODEL)
    assert not quantized
    assert all(FRONT(layer.mlp, x) is FallbackReason.OUT_OF_CONTRACT for layer in k3_model.model.layers)


def test_a_server_without_aiter_holds_no_copy(k3_model, fp8_op, monkeypatch):
    """Off ROCm a server has no AITER, whose shuffle the linear copies are laid out in: the post-load makes no copy and
    every route hands its call back, rather than failing the load."""
    monkeypatch.setitem(sys.modules, "aiter.ops.shuffle", None)
    fp8_api.attach(k3_model)
    x = randn(torch.Generator().manual_seed(3), 8, MODEL)
    for layer in k3_model.model.layers:
        assert FRONT(layer.mlp, x) is FallbackReason.OUT_OF_CONTRACT
        up = randn(torch.Generator().manual_seed(4), 8, LATENT)
        assert (
            APPLY(UnquantizedLinearMethod(), layer.mlp.routed_expert_up_proj, up)
            is FallbackReason.OUT_OF_CONTRACT
        )
        if isinstance(layer.self_attn, KdaAttention):
            assert fp8_api.in_projection(layer.self_attn, x) is None
    assert not fp8_op.calls and not fp8_op.front.calls


@pytest.mark.parametrize("mode", ["batch_invariant", "deterministic"])
def test_under_batch_invariant_or_deterministic_inference_the_copies_serve_nothing(
    k3_model, fp8_op, monkeypatch, mode
):
    """The copies' formats and the ops' K splits follow the row count, which a server running batch-invariant or
    deterministic inference must not show in its results: its MoE fronts and plain linears stay sglang's."""
    mx = MxOp()
    monkeypatch.setattr(fp8_api, "kimi_k3_mxfp8_linear", mx)
    fp8_api.attach(k3_model)
    setattr(k3_model.modes, mode, True)
    layer = k3_model.model.layers[0]
    assert (
        FRONT(layer.mlp, randn(torch.Generator().manual_seed(3), 8, MODEL)) is FallbackReason.OUT_OF_CONTRACT
    )
    up, x = layer.mlp.routed_expert_up_proj, randn(torch.Generator().manual_seed(4), 8, LATENT)
    assert APPLY(UnquantizedLinearMethod(), up, x) is FallbackReason.OUT_OF_CONTRACT
    output = torch.empty(8, MODEL, dtype=torch.bfloat16)
    assert APPLY_INTO(UnquantizedLinearMethod(), up, x, output) is FallbackReason.OUT_OF_CONTRACT
    assert not fp8_op.calls and not fp8_op.front.calls and not mx.calls


@pytest.mark.parametrize("mode", ["batch_invariant", "deterministic"])
def test_a_server_running_batch_invariant_or_deterministic_inference_makes_no_copy(
    k3_model, fp8_op, monkeypatch, mode
):
    """No route serves a copy on such a server: its post-load makes none, the memory left to sglang's KV pool (with
    the switch off again the routes find none)."""
    mx = MxOp()
    monkeypatch.setattr(fp8_api, "kimi_k3_mxfp8_linear", mx)
    setattr(k3_model.modes, mode, True)
    fp8_api.attach(k3_model)
    setattr(k3_model.modes, mode, False)
    x, up = (
        randn(torch.Generator().manual_seed(3), 8, MODEL),
        randn(torch.Generator().manual_seed(4), 8, LATENT),
    )
    for layer in k3_model.model.layers:
        assert FRONT(layer.mlp, x) is FallbackReason.OUT_OF_CONTRACT
        linear = layer.mlp.routed_expert_up_proj
        assert APPLY(UnquantizedLinearMethod(), linear, up) is FallbackReason.OUT_OF_CONTRACT
        if isinstance(layer.self_attn, KdaAttention):
            assert fp8_api.in_projection(layer.self_attn, x) is None
            layer_in = layer.self_attn.in_projection_layer
            assert APPLY(UnquantizedLinearMethod(), layer_in, x) is FallbackReason.OUT_OF_CONTRACT
    assert not fp8_op.calls and not fp8_op.front.calls and not mx.calls


# what keeps a MoE front on sglang's own merged GEMM: (the layer, its rows)
FRONT_STAYS_WITH_SGLANG = {
    "no_copy": lambda moe, x: (KimiK3MoE(torch.Generator().manual_seed(1)), x),
    "past_the_copies_rows": lambda moe, x: (
        moe,
        torch.zeros(fp8_api.MAX_ROWS + 1, MODEL, dtype=torch.bfloat16),
    ),
    "float32_rows": lambda moe, x: (moe, x.float()),
    "rows_not_dense": lambda moe, x: (
        moe,
        torch.zeros(x.shape[0], 2 * MODEL, dtype=torch.bfloat16)[:, :MODEL],
    ),
}


@pytest.mark.parametrize("change", FRONT_STAYS_WITH_SGLANG.values(), ids=list(FRONT_STAYS_WITH_SGLANG))
def test_other_moe_fronts_stay_with_sglang(k3_model, fp8_op, change):
    fp8_api.attach(k3_model)
    moe, hidden_states = change(
        k3_model.model.layers[0].mlp, randn(torch.Generator().manual_seed(3), 8, MODEL)
    )
    assert FRONT(moe, hidden_states) is FallbackReason.OUT_OF_CONTRACT and not fp8_op.front.calls


def test_a_declined_moe_front_goes_back_to_sglang_whole(k3_model, fp8_op):
    """Where the front op declines the rows, the whole front is sglang's merged GEMM: its fp8 rows alone through
    kimi_k3_fp8_linear and the router through a second GEMM would take as long."""
    fp8_api.attach(k3_model)
    fp8_op.front.reason = FallbackReason.NOT_QUALIFIED
    moe = k3_model.model.layers[0].mlp
    assert FRONT(moe, randn(torch.Generator().manual_seed(3), 8, MODEL)) is FallbackReason.NOT_QUALIFIED
    assert not fp8_op.calls and not k3_model.sglang.gemms


def test_a_latent_up_projection_holding_an_fp8_copy_runs_its_plain_linear_from_it(k3_model, fp8_op):
    """A MoE latent up-projection holding a copy: its apply is kimi_k3_fp8_linear's (bf16 out) on the copy, its
    apply_into writes the op's output into the caller's storage."""
    fp8_api.attach(k3_model)
    layer = k3_model.model.layers[1].mlp.routed_expert_up_proj
    x = randn(torch.Generator().manual_seed(4), 8, LATENT)
    out = APPLY(UnquantizedLinearMethod(), layer, x)
    ((call_x, weight, scale, out_dtype),) = fp8_op.calls
    assert call_x is x and same((weight, scale), quantized(layer.weight)) and out_dtype == torch.bfloat16
    assert torch.equal(out, (x.float() @ (weight.float() * scale[:, None]).T).bfloat16())
    output = torch.empty(8, MODEL, dtype=torch.bfloat16)
    assert APPLY_INTO(UnquantizedLinearMethod(), layer, x, output) is output and torch.equal(output, out)


def test_an_attention_o_proj_holds_no_copy(k3_model, fp8_op):
    """The attention o_proj (input 1536 wide at TP8, a shape no fp8 schema has) gets no copy: its plain linear is
    sglang's whatever the dispatcher would serve."""
    fp8_api.attach(k3_model)
    for layer in k3_model.model.layers:
        x = randn(torch.Generator().manual_seed(4), 8, O_PROJ_IN)
        assert APPLY(UnquantizedLinearMethod(), layer.self_attn.o_proj, x) is FallbackReason.OUT_OF_CONTRACT
    assert not fp8_op.calls


# what keeps a plain linear on sglang's own GEMM
LINEAR_STAYS_WITH_SGLANG = {
    "no_copy": lambda layer, x: (SimpleNamespace(weight=layer.weight), x, None),
    "bias": lambda layer, x: (layer, x, torch.zeros(MODEL, dtype=torch.bfloat16)),
    "past_the_copies_rows": lambda layer, x: (
        layer,
        torch.zeros(fp8_api.MAX_ROWS + 1, LATENT, dtype=torch.bfloat16),
        None,
    ),
    "rows_not_dense": lambda layer, x: (
        layer,
        torch.zeros(8, 2 * LATENT, dtype=torch.bfloat16)[:, :LATENT],
        None,
    ),
}


@pytest.mark.parametrize("change", LINEAR_STAYS_WITH_SGLANG.values(), ids=list(LINEAR_STAYS_WITH_SGLANG))
def test_other_plain_linears_stay_with_sglang(k3_model, fp8_op, change):
    fp8_api.attach(k3_model)
    layer, x, bias = change(
        k3_model.model.layers[1].mlp.routed_expert_up_proj, randn(torch.Generator().manual_seed(4), 8, LATENT)
    )
    assert APPLY(UnquantizedLinearMethod(), layer, x, bias) is FallbackReason.OUT_OF_CONTRACT
    output = torch.empty(x.shape[0], MODEL, dtype=torch.bfloat16)
    assert APPLY_INTO(UnquantizedLinearMethod(), layer, x, output, bias) is FallbackReason.OUT_OF_CONTRACT
    assert not fp8_op.calls


def test_a_moe_front_whose_own_op_serves_it_runs_in_one_launch(k3_model, fp8_op):
    """Where kimi_k3_fp8_moe_front serves the rows, the front is its one launch on views of one (row-major) copy's
    gate_up and latent rows and the front weight's router rows, split as sglang splits its merged front; no bf16 GEMM
    runs."""
    fp8_op.verdict = FallbackReason.NO_SCHEMA
    fp8_api.attach(k3_model)
    moe = k3_model.model.layers[0].mlp
    hidden_states = randn(torch.Generator().manual_seed(3), 8, MODEL)
    gate_up, router_logits, routed_input = FRONT(moe, hidden_states)
    ((x, gu_w, gu_s, router_w, lat_w, lat_s),) = fp8_op.front.calls
    assert x is hidden_states and gu_w.shape == (GATE_UP, MODEL) and lat_w.shape == (LATENT, MODEL)
    assert lat_w.data_ptr() == gu_w.data_ptr() + GATE_UP * MODEL  # one copy, the latent rows after gate_up's
    codes = torch.cat([gu_w.view(torch.uint8), lat_w.view(torch.uint8)]).view(torch.float8_e4m3fn)
    assert same((codes, torch.cat([gu_s, lat_s])), quantized(moe.fp8_rows()))
    assert router_w.data_ptr() == moe.front_weight[GATE_UP].data_ptr() and router_w.shape == (EXPERTS, MODEL)
    assert not fp8_op.calls and not k3_model.sglang.gemms
    assert (gate_up.shape, router_logits.shape, routed_input.shape) == (
        (8, GATE_UP),
        (8, EXPERTS),
        (8, LATENT),
    )
    assert routed_input.dtype == torch.bfloat16 and routed_input.is_contiguous()


def test_a_server_whose_front_op_alone_has_a_schema_still_holds_the_copy(k3_model, fp8_op):
    """The front's copy is made where either op serves it: here only kimi_k3_fp8_moe_front; the linear projections
    hold none."""
    fp8_op.verdict, fp8_op.front.verdict = FallbackReason.NO_SCHEMA, None
    fp8_api.attach(k3_model)
    x = randn(torch.Generator().manual_seed(3), 8, MODEL)
    for layer in k3_model.model.layers:
        assert not isinstance(FRONT(layer.mlp, x), FallbackReason)
        if isinstance(layer.self_attn, KdaAttention):
            assert fp8_api.in_projection(layer.self_attn, x) is None
    assert len(fp8_op.front.calls) == len(k3_model.model.layers) and not fp8_op.calls


class MxOp:
    """kimi_k3_mxfp8_linear as the plain linear route sees it: the call recorded, zeros of out's shape returned (into
    ``out`` where given); or ``reason``. ``serving`` serves every call."""

    def __init__(self):
        self.reason, self.calls = None, []

    def __call__(self, x, weight, weight_scale, out_dtype=None, out=None):
        self.calls.append((x, weight, weight_scale, out_dtype))
        if self.reason is not None:
            return self.reason
        y = torch.zeros(x.shape[0], weight.shape[0], dtype=out_dtype)
        return y if out is None else out.copy_(y)

    def serving(self, x, weight, weight_scale, out_dtype=None):
        return SimpleNamespace(misc={})


@pytest.mark.parametrize("rows", [8, fp8_api.MX_MAX_ROWS, fp8_api.MX_MAX_ROWS + 1])
def test_an_in_projection_holding_an_mxfp8_copy_runs_its_linear_from_it(k3_model, fp8_op, monkeypatch, rows):
    """A merged in-projection whose weight tiles (16-row tiles of 128-wide chunks) gets an MXFP8 copy; its plain
    linear is kimi_k3_mxfp8_linear's on that copy up to MX_MAX_ROWS rows, sglang's past them."""
    mx = MxOp()
    monkeypatch.setattr(fp8_api, "kimi_k3_mxfp8_linear", mx)
    attn = k3_model.model.layers[0].self_attn
    weight = randn(torch.Generator().manual_seed(6), 32, MODEL)
    attn.use_in_projection_weight(weight)
    fp8_api.attach(k3_model)
    x = randn(torch.Generator().manual_seed(7), rows, MODEL)
    out = APPLY(UnquantizedLinearMethod(), attn.in_projection_layer, x)
    if rows > fp8_api.MX_MAX_ROWS:
        assert out is FallbackReason.OUT_OF_CONTRACT and not mx.calls
        return
    ((call_x, codes, scales, out_dtype),) = mx.calls
    want_codes, want_scales = fp8_api.quantize_mx(weight)
    assert call_x is x and out_dtype == torch.bfloat16 and out.shape == (rows, 32)
    assert codes.dtype == torch.float8_e4m3fn and torch.equal(
        codes.view(torch.uint8), want_codes.view(torch.uint8)
    )
    assert torch.equal(scales.view(torch.uint8), want_scales.view(torch.uint8))


def test_an_mxfp8_copy_that_declines_hands_its_rows_back(k3_model, fp8_op, monkeypatch):
    """Where kimi_k3_mxfp8_linear declines, the plain linear goes on as without the copy (no fp8 copy here: sglang's)."""
    mx = MxOp()
    monkeypatch.setattr(fp8_api, "kimi_k3_mxfp8_linear", mx)
    attn = k3_model.model.layers[0].self_attn
    attn.use_in_projection_weight(randn(torch.Generator().manual_seed(6), 32, MODEL))
    fp8_api.attach(k3_model)
    mx.reason = FallbackReason.NOT_QUALIFIED
    x = randn(torch.Generator().manual_seed(7), 8, MODEL)
    assert APPLY(UnquantizedLinearMethod(), attn.in_projection_layer, x) is FallbackReason.OUT_OF_CONTRACT
    assert len(mx.calls) == 1 and not fp8_op.calls


def test_a_second_post_load_keeps_the_in_projections_mxfp8_copy_in_its_storage(k3_model, fp8_op, monkeypatch):
    """sglang makes the merged in-projection's stand-in layer anew at every post-load: the MXFP8 copy captured graphs
    read stays where it was, refreshed in place with the new weight's codes, and the new stand-in runs from it."""
    mx = MxOp()
    monkeypatch.setattr(fp8_api, "kimi_k3_mxfp8_linear", mx)
    attn = k3_model.model.layers[0].self_attn
    attn.use_in_projection_weight(randn(torch.Generator().manual_seed(6), 32, MODEL))
    fp8_api.attach(k3_model)
    x = randn(torch.Generator().manual_seed(7), 8, MODEL)
    APPLY(UnquantizedLinearMethod(), attn.in_projection_layer, x)
    weight = randn(torch.Generator().manual_seed(8), 32, MODEL)
    attn.use_in_projection_weight(weight)
    fp8_api.attach(k3_model)
    APPLY(UnquantizedLinearMethod(), attn.in_projection_layer, x)
    (_, held, held_scales, _), (_, codes, scales, _) = mx.calls
    assert codes.data_ptr() == held.data_ptr() and scales.data_ptr() == held_scales.data_ptr()
    want_codes, want_scales = fp8_api.quantize_mx(weight)
    assert torch.equal(codes.view(torch.uint8), want_codes.view(torch.uint8))
    assert torch.equal(scales.view(torch.uint8), want_scales.view(torch.uint8))


class MxFrontOp:
    """kimi_k3_mxfp8_moe_front as the front route sees it: the call recorded, zeros of the front's float32 shape
    returned; or ``reason``. ``serving`` serves every call."""

    def __init__(self):
        self.reason, self.calls = None, []

    def __call__(self, x, gate_up_weight, gate_up_scale, router_weight, latent_weight, latent_scale):
        self.calls.append((x, gate_up_weight, gate_up_scale, router_weight, latent_weight, latent_scale))
        if self.reason is not None:
            return self.reason
        rows = gate_up_weight.shape[0] + router_weight.shape[0] + latent_weight.shape[0]
        return torch.zeros(x.shape[0], rows)

    def serving(self, x, *weights):
        return SimpleNamespace(misc={})


@pytest.mark.parametrize("rows", [8, fp8_api.MX_MAX_ROWS, fp8_api.MX_MAX_ROWS + 1])
def test_a_moe_front_holding_an_mxfp8_copy_runs_from_it(k3_model, fp8_op, monkeypatch, rows):
    """A MoE front gets an MXFP8 copy of its [gate_up | latent] rows; up to MX_MAX_ROWS rows the front is
    kimi_k3_mxfp8_moe_front's one launch on views of that copy's blocks and the front weight's router rows, split as
    sglang splits its merged front; past them, sglang's."""
    mx = MxFrontOp()
    monkeypatch.setattr(fp8_api, "kimi_k3_mxfp8_moe_front", mx)
    fp8_api.attach(k3_model)
    moe = k3_model.model.layers[0].mlp
    hidden_states = randn(torch.Generator().manual_seed(3), rows, MODEL)
    front = FRONT(moe, hidden_states)
    if rows > fp8_api.MX_MAX_ROWS:
        assert front is FallbackReason.OUT_OF_CONTRACT and not mx.calls and not fp8_op.front.calls
        return
    ((x, gu_w, gu_s, router_w, lat_w, lat_s),) = mx.calls
    codes, scales = fp8_api.quantize_mx(moe.fp8_rows())
    assert x is hidden_states and not fp8_op.front.calls and not k3_model.sglang.gemms
    for (w, s), (lo, hi) in (((gu_w, gu_s), (0, GATE_UP)), ((lat_w, lat_s), (GATE_UP, GATE_UP + LATENT))):
        assert w.dtype == torch.float8_e4m3fn and torch.equal(
            w.view(torch.uint8), codes[lo:hi].view(torch.uint8)
        )
        assert torch.equal(s.view(torch.uint8), scales[lo:hi].view(torch.uint8))
    assert router_w.data_ptr() == moe.front_weight[GATE_UP].data_ptr() and router_w.shape == (EXPERTS, MODEL)
    gate_up, router_logits, routed_input = front
    assert (gate_up.shape, router_logits.shape, routed_input.shape) == (
        (rows, GATE_UP),
        (rows, EXPERTS),
        (rows, LATENT),
    )


def test_an_mxfp8_front_that_declines_hands_its_rows_to_the_fp8_copy(k3_model, fp8_op, monkeypatch):
    """Where kimi_k3_mxfp8_moe_front declines rows the fp8 copy serves, the front is kimi_k3_fp8_moe_front's."""
    mx = MxFrontOp()
    monkeypatch.setattr(fp8_api, "kimi_k3_mxfp8_moe_front", mx)
    fp8_api.attach(k3_model)
    mx.reason = FallbackReason.NOT_QUALIFIED
    moe = k3_model.model.layers[0].mlp
    gate_up, _, _ = FRONT(moe, randn(torch.Generator().manual_seed(3), 8, MODEL))
    assert len(mx.calls) == 1 and len(fp8_op.front.calls) == 1 and gate_up.shape == (8, GATE_UP)


def mxfp8_copy_of(weight):
    """A stand-in MXFP8 copy of a merged in-projection weight: (codes, scales) of its shape."""
    return weight.clone(), torch.ones(weight.shape[0], weight.shape[1] // 32)


def test_on_sglang_1_0_past_the_merged_limit_the_in_projection_reads_its_mxfp8_copy(gated, monkeypatch):
    """Past sglang's merged token limit, where sglang runs [q, k, v, g] and [f_a | b] as two GEMMs, a layer holding
    the merged weight's MXFP8 copy runs the in-projection merged through kimi_k3_mxfp8_linear (bf16 out) on the
    step's rows; the gated verify takes f_a, f_b left to it."""
    hip = on_sglang_1_0(gated, monkeypatch)
    mx = MxOp()
    monkeypatch.setattr(fp8_api, "kimi_k3_mxfp8_linear", mx)
    copy = mxfp8_copy_of(gated.merged.weight)
    gated.layer.hold_mxfp8_copy(copy)
    gated.layer.limit_merged_rows(TOKENS - 1)
    assert gated.run().shape == (1, TOKENS, HEADS, DIM) and gated.layer.normed is False
    ((x, codes, scales, out_dtype),) = mx.calls
    assert x is gated.run.hidden_states and (codes, scales) == copy and out_dtype == torch.bfloat16
    assert not hip.calls and not gated.fa_op.calls and len(gated.op.calls) == 1


def test_past_the_merged_limit_without_a_serving_mxfp8_copy_the_in_projection_is_sglangs(
    in_proj, monkeypatch
):
    """Past the limit, a layer without the copy, or whose copy declines the rows, hands the in-projection back."""
    mx = MxOp()
    monkeypatch.setattr(fp8_api, "kimi_k3_mxfp8_linear", mx)
    layer = KimiK3DeltaAttention(in_proj.weights, merged_in_proj=True)
    layer.limit_merged_rows(IN_ROWS - 1)
    assert IN_PROJ(layer, in_proj.hidden_states, False) is FallbackReason.OUT_OF_CONTRACT and not mx.calls
    layer.hold_mxfp8_copy(mxfp8_copy_of(layer.merged_weight))
    mx.reason = FallbackReason.NOT_QUALIFIED
    assert (
        IN_PROJ(layer, in_proj.hidden_states, False) is FallbackReason.OUT_OF_CONTRACT and len(mx.calls) == 1
    )


@pytest.mark.parametrize("mode", ["batch_invariant", "deterministic"])
def test_under_batch_invariant_or_deterministic_inference_a_merged_in_projection_is_sglangs(
    in_proj, monkeypatch, mode
):
    """sglang 1.0.0's merged in-projection, past its limit too, stays sglang's on a server running batch-invariant or
    deterministic inference: its copies' formats follow the row count."""
    mx = MxOp()
    monkeypatch.setattr(fp8_api, "kimi_k3_mxfp8_linear", mx)
    setattr(in_proj.sglang, mode, True)
    layer = KimiK3DeltaAttention(in_proj.weights, merged_in_proj=True)
    layer.hold_mxfp8_copy(mxfp8_copy_of(layer.merged_weight))
    layer.limit_merged_rows(IN_ROWS - 1)
    assert IN_PROJ(layer, in_proj.hidden_states, False) is FallbackReason.OUT_OF_CONTRACT and not mx.calls


@pytest.mark.parametrize("defer_f_b", [False, True])
def test_past_the_merged_limit_f_b_runs_as_sglangs_merged_branch_runs_it(in_proj, monkeypatch, defer_f_b):
    """Outside a gated verify, past the limit the MXFP8 copy's merged GEMM is split as sglang splits its merged
    in-projection, f_b applied to f_a in place by AITER's tuned GEMM (sglang's merged branch on gfx950), or f_a the
    forget gate where f_b is deferred to the fused decode."""
    hip = ModuleType("sglang.srt.models.kimi_k3_amd.kimi_k3_hip")
    hip.calls = []
    hip.kda_f_b_gemm_hip = lambda f_a, w: hip.calls.append((f_a, w)) or tiny_gemm(f_a, w)
    monkeypatch.setitem(sys.modules, hip.__name__, hip)
    mx = MxOp()
    monkeypatch.setattr(fp8_api, "kimi_k3_mxfp8_linear", mx)
    layer = KimiK3DeltaAttention(in_proj.weights, merged_in_proj=True)
    layer.hold_mxfp8_copy(mxfp8_copy_of(layer.merged_weight))
    layer.limit_merged_rows(IN_ROWS - 1)
    qkv, beta, forget_gate, g = IN_PROJ(layer, in_proj.hidden_states, defer_f_b)
    assert (qkv.shape, beta.shape, g.shape) == (
        (IN_ROWS, 3 * HEADS * DIM),
        (IN_ROWS, HEADS),
        (IN_ROWS, HEADS * DIM),
    )
    if defer_f_b:
        assert not hip.calls and forget_gate.shape == (IN_ROWS, DIM)
        return
    ((f_a, w),) = hip.calls
    assert w is in_proj.weights[2] and f_a.shape == (IN_ROWS, DIM) and forget_gate.shape == (IN_ROWS, FORGET)
