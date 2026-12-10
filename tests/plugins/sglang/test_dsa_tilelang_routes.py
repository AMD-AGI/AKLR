# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The route of the DSA backend's tilelang sparse MLA (DeepseekSparseAttnBackend._forward_tilelang, sglang 0.5.23):
which op each call goes to (a decode's to dsa_sparse_mla_decode, an extend's to dsa_sparse_mla_prefill, a speculative
step's to sparse_mla_verify), each against tilelang, on stand-ins of sglang's modules and of its backend; and the
route of sglang 0.5.24's own gfx950 sparse MLA prefill (sparse_mla_prefill_gfx950) to dsa_sparse_mla_fp8_ds_prefill."""

import pkgutil
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.dsa_backend import api as dsa_api
from aklr.plugins.sglang.layers.dsa_backend_hip import api as hip_api
from aklr.plugins.sglang.layers.sparse_mla import api

HEADS, WIDTH, LATENT, TOPK, SLOTS = 2, 576, 512, 64, 128
TARGET = "sglang.srt.layers.attention.dsa_backend.DeepseekSparseAttnBackend._forward_tilelang"
TRITON_DECODE = "sglang.srt.layers.attention.dsa_backend.DeepseekSparseAttnBackend._forward_triton_decode"
HIP_PREFILL = "sglang.kernels.ops.attention.dsa.sparse_mla_prefill_gfx950.sparse_mla_prefill_gfx950"
KIMI_K31 = "KimiK31ForConditionalGeneration"
ROUTES = {declared.target: declared.route for declared in hook.routes()}


class Op:
    """An op stand-in that records its calls and returns ``result``, else a [tokens, heads, latent] of each
    token's index; ``asked`` the calls whose verdict it gave without running (a ``result`` that is a reason,
    else that it serves)."""

    def __init__(self, result=None):
        self.result, self.calls, self.asked = result, [], []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.result is not None:
            return self.result
        tokens = kwargs["q"].shape[0]
        return torch.arange(tokens, dtype=torch.float32)[:, None, None].expand(tokens, HEADS, LATENT).clone()

    def fallback_reason(self, **kwargs):
        self.asked.append(kwargs)
        return self.result if isinstance(self.result, FallbackReason) else None


class Backend:
    """sglang 0.5.23.dev20261120's DeepseekSparseAttnBackend as the routes read it: no dcp_size, an
    attn_dcp_size, and forward_metadata's host lengths."""

    def __init__(self, extend_lens, seq_lens_sum, attn_dcp_size=1):
        self.attn_dcp_size = attn_dcp_size
        self.forward_metadata = SimpleNamespace(
            dsa_extend_seq_lens_list=extend_lens, seq_lens_sum=seq_lens_sum
        )


@pytest.fixture
def sglang(monkeypatch):
    """sglang's runtime context, forward context and DSA backend; returns a setter of this forward's backend
    and speculative algorithm."""
    state = SimpleNamespace(backend=None, algorithm=None)
    modules = {
        "sglang.srt.runtime_context": dict(
            get_spec=lambda: SimpleNamespace(speculative_algorithm=state.algorithm)
        ),
        "sglang.srt.model_executor.forward_context": dict(
            has_forward_context=lambda: state.backend is not None, get_attn_backend=lambda: state.backend
        ),
        "sglang.srt.layers.attention.dsa_backend": dict(DeepseekSparseAttnBackend=Backend),
    }
    for name, attrs in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(hook, "version", lambda dist: "0.5.23")
    return state


@pytest.fixture
def ops(monkeypatch):
    decode, prefill, verify = Op(), Op(), Op()
    monkeypatch.setattr(api, "dsa_sparse_mla_decode", decode)
    monkeypatch.setattr(api, "dsa_sparse_mla_prefill", prefill)
    monkeypatch.setattr(api, "sparse_mla_verify", verify)
    return SimpleNamespace(decode=decode, prefill=prefill, verify=verify)


def call(backend, tokens):
    q_all = torch.randn(tokens, HEADS, WIDTH, dtype=torch.bfloat16)
    kv_cache = torch.zeros(SLOTS, 1, WIDTH, dtype=torch.float8_e4m3fn)
    page_table_1 = torch.randint(0, SLOTS, (tokens, TOPK), dtype=torch.int32)
    output = ROUTES[TARGET](backend, q_all, kv_cache, LATENT, page_table_1, 0.0625)
    return output, q_all, kv_cache, page_table_1


def test_the_route_admits_the_dev_build_the_image_runs(monkeypatch):
    """sglang 0.5.23.dev20261120, a pre-release of 0.5.23, which an exact "0.5.23" does not admit."""
    registered = []
    registry = ModuleType("sglang.srt.plugins.hook_registry")
    registry.HookType = SimpleNamespace(AROUND="around")
    registry.HookRegistry = SimpleNamespace(register=lambda *args: registered.append(args))
    monkeypatch.setitem(sys.modules, registry.__name__, registry)
    # external distribution metadata and Python resolution, not AKLR routing internals
    monkeypatch.setattr(hook, "version", lambda dist: "0.5.23.dev20261120+g28e5763574")
    monkeypatch.setattr(pkgutil, "resolve_name", lambda target: None)
    hook.install()
    assert TARGET in [name for name, _, _ in registered]


def test_a_decode_runs_the_decode_op_against_tilelang(sglang, ops):
    sglang.backend = Backend([1, 1, 1], seq_lens_sum=9000)
    output, q_all, kv_cache, page_table_1 = call(sglang.backend, 3)
    ((kwargs,),) = [ops.decode.calls]
    assert not ops.prefill.calls and not ops.verify.calls
    assert kwargs["native"] == "tilelang" and kwargs["sm_scale"] == 0.0625
    assert kwargs["q"].dtype == torch.float8_e4m3fn
    assert torch.equal(kwargs["q"].float(), q_all.to(torch.float8_e4m3fn).float())
    assert kwargs["kv_cache"].shape == (SLOTS, WIDTH) and kwargs["topk_indices"] is page_table_1
    # [tokens, heads, v_head_dim], as _forward_tilelang returns it on 0.5.23
    assert output.shape == (3, HEADS, LATENT)


@pytest.mark.parametrize(
    "extend_lens, seq_lens_sum",
    [([512, 512], 1024), ([1024], 9216), ([300, 724], 5000)],
    ids=["new_sequences", "onto_a_prefix", "new_and_onto_a_prefix"],
)
def test_an_extend_runs_the_prefill_op_against_tilelang(sglang, ops, extend_lens, seq_lens_sum):
    sglang.backend = Backend(extend_lens, seq_lens_sum)
    output, _, _, page_table_1 = call(sglang.backend, 1024)
    ((kwargs,),) = [ops.prefill.calls]
    assert not ops.decode.calls and not ops.verify.calls
    assert kwargs["native"] == "tilelang" and kwargs["kv_cache"].shape == (SLOTS, WIDTH)
    assert kwargs["topk_indices"] is page_table_1
    assert torch.equal(output, torch.arange(1024.0)[:, None, None].expand(1024, HEADS, LATENT))


def test_an_extend_off_the_measured_sizes_runs_padded_to_the_next(sglang, ops):
    """Prefill is measured every 1024 tokens: 1500 tokens run as 2048, the 548 more reading no slot."""
    sglang.backend = Backend([1500], 1500)
    output, q_all, _, page_table_1 = call(sglang.backend, 1500)
    ((kwargs,),) = [ops.prefill.calls]
    assert kwargs["q"].shape == (2048, HEADS, WIDTH) and kwargs["topk_indices"].shape == (2048, TOPK)
    assert torch.equal(kwargs["q"][:1500].float(), q_all.to(torch.float8_e4m3fn).float())
    assert torch.equal(kwargs["topk_indices"][:1500], page_table_1)
    assert (kwargs["topk_indices"][1500:] == -1).all()
    assert torch.equal(output, torch.arange(1500.0)[:, None, None].expand(1500, HEADS, LATENT))


def test_a_speculative_step_runs_sparse_mla_verify(sglang, ops):
    sglang.backend, sglang.algorithm = Backend([1, 1, 1], 9000), "EAGLE"
    call(sglang.backend, 3)
    assert not ops.decode.calls and not ops.prefill.calls
    assert ops.verify.calls[0]["native"] == "tilelang"


def test_a_decode_context_parallel_rank_stays_with_sglang(sglang, ops):
    """Its pool holds every attn_dcp_size-th slot under global indices."""
    sglang.backend = Backend([1, 1], seq_lens_sum=9000, attn_dcp_size=2)
    output, *_ = call(sglang.backend, 2)
    assert output is FallbackReason.OUT_OF_CONTRACT
    assert not ops.decode.calls and not ops.prefill.calls and not ops.verify.calls


def test_a_declined_decode_goes_back_to_sglang(sglang, ops):
    sglang.backend = Backend([1, 1], seq_lens_sum=9000)
    ops.decode.result = FallbackReason.NO_WORKLOAD
    output, *_ = call(sglang.backend, 2)
    assert output is FallbackReason.NO_WORKLOAD


def test_the_triton_decode_route_reads_attn_dcp_size(sglang, monkeypatch):
    """_forward_triton_decode's route on a backend with attn_dcp_size and no dcp_size."""
    decode = Op()
    monkeypatch.setattr(dsa_api, "dsa_sparse_mla_decode", decode)
    q = torch.zeros(2, HEADS, WIDTH, dtype=torch.float8_e4m3fn)
    kv_cache = torch.zeros(SLOTS, 1, WIDTH, dtype=torch.float8_e4m3fn)
    table = torch.zeros(2, TOPK, dtype=torch.int32)
    triton_decode = ROUTES[TRITON_DECODE]
    args = (q[..., :LATENT], q[..., LATENT:], kv_cache, LATENT, table, 0.0625)
    assert triton_decode(Backend([1, 1], 9000), *args).shape == (2, HEADS, LATENT)
    assert triton_decode(Backend([1, 1], 9000, attn_dcp_size=2), *args) is (FallbackReason.OUT_OF_CONTRACT)
    assert len(decode.calls) == 1


def hip_prefill_call(**changes):
    """sparse_mla_prefill_gfx950's call on three tokens: q_nope and q_rope the views of one [tokens, heads, 576]
    query, the fp8_ds pool's 656-byte rows, and the indices as the indexer hands them, [tokens, 1, topk]."""
    q = torch.randn(3, HEADS, WIDTH, dtype=torch.bfloat16)
    return {
        "q_nope": q[..., :LATENT],
        "q_rope": q[..., LATENT:],
        "kv": torch.zeros(SLOTS, 1, 656, dtype=torch.uint8),
        "indices": torch.zeros(3, 1, TOPK, dtype=torch.int32),
        "sm_scale": 0.0625,
        **changes,
    }


def hip_prefill_dcp_call(**changes):
    """The call as forward_absorb_rocm_core makes it under decode context parallelism (--dcp-size above 1, where
    it does not fuse the RoPE): q_nope the absorb's [heads, tokens, 512] output transposed, q_rope a tensor of
    its own."""
    absorbed = torch.randn(HEADS, 3, LATENT, dtype=torch.bfloat16)
    q_rope = torch.randn(3, HEADS, WIDTH - LATENT, dtype=torch.bfloat16)
    return hip_prefill_call(**{"q_nope": absorbed.transpose(0, 1), "q_rope": q_rope} | changes)


@pytest.fixture
def server_model(monkeypatch):
    """sglang's process configuration and is_kimi_k31: the server's model (``arch``, Kimi-K3.1's unless a test
    sets another), or no configuration published yet (``published`` False)."""
    state = SimpleNamespace(arch=KIMI_K31, published=True)

    def process_model_config():
        if not state.published:
            raise ValueError("model is not published")
        return SimpleNamespace(hf_config=SimpleNamespace(architectures=[state.arch]))

    modules = {
        "sglang.srt.runtime_context": dict(process_model_config=process_model_config),
        "sglang.srt.configs.model_config": dict(
            is_kimi_k31=lambda config: config.architectures[0] == KIMI_K31
        ),
    }
    for name, attrs in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    return state


@pytest.fixture
def hip_prefill(monkeypatch, server_model):
    """dsa_sparse_mla_fp8_ds_prefill, recording its calls and returning ``result``, on a Kimi-K3.1 server."""
    output, lse = torch.ones(3, HEADS, LATENT, dtype=torch.bfloat16), torch.ones(3, HEADS)
    op = Op(result=(output, lse))
    monkeypatch.setattr(hip_api, "dsa_sparse_mla_fp8_ds_prefill", op)
    return op


@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize("squeezed", [False, True], ids=["indices_3d", "indices_2d"])
def test_a_gfx950_sparse_mla_prefill_is_one_op_on_the_whole_query(hip_prefill, return_lse, squeezed):
    """The op takes the one query q_nope and q_rope are views of, the pool as [slots, 656] bytes and the
    indices as [tokens, topk], all in place, unasked before; its output goes back as sglang's
    [1, tokens, heads, 512], with the LSE when asked."""
    call = hip_prefill_call()
    if squeezed:
        call["indices"] = call["indices"].squeeze(1)
    returned = ROUTES[HIP_PREFILL](**call, return_lse=return_lse)
    (op,) = hip_prefill.calls
    assert hip_prefill.asked == []
    assert op["q"].shape == (3, HEADS, WIDTH) and op["q"].data_ptr() == call["q_nope"].data_ptr()
    assert op["kv_cache"].shape == (SLOTS, 656) and op["kv_cache"].data_ptr() == call["kv"].data_ptr()
    assert op["indices"].shape == (3, TOPK) and op["indices"].data_ptr() == call["indices"].data_ptr()
    assert op["sm_scale"] == 0.0625
    output, lse = hip_prefill.result
    if return_lse:
        assert returned[0].shape == (1, 3, HEADS, LATENT) and returned[1] is lse
    else:
        assert returned.shape == (1, 3, HEADS, LATENT) and returned.data_ptr() == output.data_ptr()


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"q_nope": torch.randn(3, HEADS, LATENT, dtype=torch.bfloat16)},
        {"q_nope": torch.randn(3, HEADS, WIDTH, dtype=torch.bfloat16)[..., :LATENT]},
    ],
    ids=["absorb_output_transposed", "dense_nope", "nope_of_another_query"],
)
def test_a_gfx950_sparse_mla_prefill_under_dcp_is_one_op_on_a_copy_of_the_query(hip_prefill, changes):
    """A q_nope and a q_rope that are not the two views of one query, as a server with --dcp-size 8 hands them:
    the op is asked with a dense [tokens, heads, 576] of its own, and runs on that with the two copied in; the
    pool and the indices stay in place."""
    call = hip_prefill_dcp_call(**changes)
    returned = ROUTES[HIP_PREFILL](**call, return_lse=True)
    (asked,), (op,) = hip_prefill.asked, hip_prefill.calls
    assert op["q"] is asked["q"] and op["q"].shape == (3, HEADS, WIDTH) and op["q"].is_contiguous()
    assert op["q"].dtype == torch.bfloat16
    assert torch.equal(op["q"][..., :LATENT], call["q_nope"])
    assert torch.equal(op["q"][..., LATENT:], call["q_rope"])
    assert op["kv_cache"].data_ptr() == call["kv"].data_ptr()
    assert op["indices"].shape == (3, TOPK) and op["indices"].data_ptr() == call["indices"].data_ptr()
    assert returned[0].shape == (1, 3, HEADS, LATENT) and returned[1] is hip_prefill.result[1]


@pytest.mark.parametrize(
    "indices",
    [
        torch.randint(-1, SLOTS, (3, 1, TOPK), dtype=torch.int64),
        torch.randint(-1, SLOTS, (3, 2 * TOPK), dtype=torch.int32)[:, ::2],
    ],
    ids=["int64_indices", "strided_indices"],
)
def test_a_gfx950_sparse_mla_prefill_takes_its_indices_dense_int32(hip_prefill, indices):
    """Indices of another dtype or strided, which sglang's wrapper makes dense int32 for its kernel: the op is
    asked first, and runs on a dense int32 copy of them, the query still in place."""
    call = hip_prefill_call(indices=indices)
    ROUTES[HIP_PREFILL](**call)
    (asked,), (op,) = hip_prefill.asked, hip_prefill.calls
    assert op["indices"] is asked["indices"] and op["indices"].dtype == torch.int32
    assert op["indices"].is_contiguous() and torch.equal(op["indices"], indices.reshape(3, TOPK))
    assert op["q"].data_ptr() == call["q_nope"].data_ptr()


@pytest.mark.parametrize(
    "changes",
    [
        {"d_v": 256},
        {"q_rope": torch.zeros(3, HEADS, WIDTH - LATENT)},
        {"q_rope": torch.zeros(3, HEADS, WIDTH - LATENT + 8, dtype=torch.bfloat16)},
    ],
    ids=["value_width", "fp32_rope", "wider_rope"],
)
def test_a_gfx950_sparse_mla_prefill_of_another_query_stays_on_sglang(hip_prefill, changes):
    """Another value width, or a q_nope and a q_rope that are not one dtype's [tokens, heads, 512] and
    [tokens, heads, 64], stay on sglang, the op not asked."""
    assert ROUTES[HIP_PREFILL](**hip_prefill_call(**changes)) is FallbackReason.OUT_OF_CONTRACT
    assert hip_prefill.calls == [] and hip_prefill.asked == []


@pytest.mark.parametrize("call", [hip_prefill_call, hip_prefill_dcp_call], ids=["one_query", "dcp"])
def test_a_gfx950_sparse_mla_prefill_the_op_declines_stays_on_sglang(hip_prefill, call):
    """The op's reason goes back to sglang; for a call that needs a copy it is the verdict asked before one is
    made, the op not run."""
    hip_prefill.result = FallbackReason.NO_WORKLOAD
    assert ROUTES[HIP_PREFILL](**call(), return_lse=True) is FallbackReason.NO_WORKLOAD
    asked_then_run = (1, 0) if call is hip_prefill_dcp_call else (0, 1)
    assert (len(hip_prefill.asked), len(hip_prefill.calls)) == asked_then_run


@pytest.mark.parametrize("call", [hip_prefill_call, hip_prefill_dcp_call], ids=["one_query", "dcp"])
def test_a_gfx950_sparse_mla_prefill_of_another_model_stays_on_sglang(hip_prefill, server_model, call):
    """Another model on the same build (here DeepSeek-V3.2): sglang writes its pool's scales as amax / 448, not
    powers of two, which the kernel's QK would read by their exponent alone; the call stays on sglang, the op not
    asked."""
    server_model.arch = "DeepseekV32ForCausalLM"
    assert ROUTES[HIP_PREFILL](**call(), return_lse=True) is FallbackReason.OUT_OF_CONTRACT
    assert hip_prefill.calls == [] and hip_prefill.asked == []


def test_a_gfx950_sparse_mla_prefill_waits_for_sglang_to_publish_its_model(hip_prefill, server_model):
    """Before sglang has published its configuration a call stays on sglang; once it has, Kimi-K3.1's call is
    the op's."""
    server_model.published = False
    assert ROUTES[HIP_PREFILL](**hip_prefill_call()) is FallbackReason.OUT_OF_CONTRACT
    assert hip_prefill.calls == []
    server_model.published = True
    ROUTES[HIP_PREFILL](**hip_prefill_call())
    assert len(hip_prefill.calls) == 1
