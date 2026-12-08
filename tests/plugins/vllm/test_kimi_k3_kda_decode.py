# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's KDA speculative decode on vLLM (kda.py's fused_recurrent_kda) to AKLR's kimi_k3_kda_decode_spec: what
the route takes, how it hands vLLM's tensors over, and which calls go back to vLLM. Then the same verify step's whole
layer between its in-projection and o_proj (KimiK3DeltaAttention.forward) to kimi_k3_kda_core."""

import inspect
import itertools
import sys
import types
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.core.contract.registry import ContractRegistry
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.kimi_k3.kda_core import api as core_api
from aklr.plugins.vllm.models.kimi_k3.kda_decode import api
from aklr.plugins.vllm.models.kimi_k3.kda_spec_meta import api as meta_api

CALLEE = "vllm.models.kimi_k3.amd.kda.fused_recurrent_kda"
(FUSED_RECURRENT_KDA,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)
LAYER_CALLEE = "vllm.models.kimi_k3.amd.kda.KimiK3DeltaAttention.forward"
(KDA_LAYER,) = (declared.route for declared in hook.routes() if declared.callee == LAYER_CALLEE)
# the op's parameters, before a test stands the op in
OP_PARAMETERS = inspect.signature(api.kimi_k3_kda_decode_spec)

HEADS, DIM, CONV = 2, 128, 96
# K3's row of the fused projection on a rank of 12 heads: q, k, v, g (4 * 12 * 128), f_a (128), beta (12), padding (4)
PROJ_ROW, BETA_AT = 6288, 4 * 12 * 128 + 128


class Op:
    """The op as the route sees it, recording its calls and returning the out rows it was handed."""

    def __init__(self):
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return kwargs["out"]


def unasked(*args, **kwargs):
    pytest.fail("the op ran")


# vLLM 0.34.0's and 0.32.1rc1.dev276's fused_recurrent_kda
VLLM_SPEC_PARAMETERS = (
    "q k v raw_g raw_beta A_log dt_bias lower_bound initial_state cu_seqlens ssm_state_indices num_accepted_tokens "
    "uniform_sequence_length out fuse_gate"
).split()
SPEC_SLOTS = 16


def test_the_speculative_route_takes_vllms_parameters():
    assert list(inspect.signature(FUSED_RECURRENT_KDA).parameters) == VLLM_SPEC_PARAMETERS


def vllm_spec_call(accepted=(2, 1), window=3, heads=HEADS, table_width=None, padding=False):
    """A speculative batch as kda.py makes it: q, k and v split from the convolution's packed rows, the gate [1, n,
    heads, dim], beta a column of the fused projection, the state pages, each window's slots a row of a dense buffer
    (the graph's; a block table of table_width columns, else), the accepted counts, the windows' offsets and length,
    out the batch's rows of core_attn_out. ``padding``: the last window's slots are the null block, as vLLM pads."""
    gen = torch.Generator().manual_seed(1)
    n_seqs = len(accepted)
    n = n_seqs * window

    def randn(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=gen) * scale).to(dtype)

    mixed = randn(n, 3 * heads * DIM)
    q, k, v = (x.unflatten(1, (heads, DIM)).unsqueeze(0) for x in mixed.split(heads * DIM, dim=-1))
    projection = randn(n, PROJ_ROW)
    pages = torch.randn(SPEC_SLOTS, heads * DIM * DIM + CONV, generator=gen)
    slots = (torch.randperm(SPEC_SLOTS - 1, generator=gen)[:n] + 1).to(torch.int32).view(n_seqs, window)
    if padding:
        slots[-1] = 0
    table = torch.zeros(n_seqs, table_width or window, dtype=torch.int32)
    table[:, :window] = slots
    return dict(
        q=q,
        k=k,
        v=v,
        raw_g=randn(n, heads * DIM, scale=DIM**-0.5).view(1, n, heads, DIM),
        raw_beta=projection[:, BETA_AT : BETA_AT + heads].unsqueeze(0),
        A_log=torch.rand(heads, generator=gen).mul(15).add(1).log(),
        dt_bias=torch.randn(heads * DIM, generator=gen),
        lower_bound=-5.0,
        initial_state=pages[:, : heads * DIM * DIM].view(SPEC_SLOTS, heads, DIM, DIM),
        cu_seqlens=torch.arange(n_seqs + 1, dtype=torch.int32) * window,
        ssm_state_indices=table if table_width is None else table[:, :window],
        num_accepted_tokens=torch.tensor(accepted, dtype=torch.int32),
        uniform_sequence_length=window,
        out=torch.empty(1, n + 2, heads, DIM, dtype=torch.bfloat16)[:, :n],
    ), pages


@pytest.fixture
def spec_op(monkeypatch):
    fake = Op()
    monkeypatch.setattr(api, "kimi_k3_kda_decode_spec", fake)
    return fake


def test_a_speculative_call_returns_vllms_out_and_state(spec_op):
    call, _ = vllm_spec_call()
    out, state = FUSED_RECURRENT_KDA(**call)
    assert out is call["out"] and state is call["initial_state"]


def test_the_speculative_route_hands_over_views_of_vllms_tensors(spec_op):
    """No copy: q, k and v as the (n, 3 heads, dim) rows they split, beta's column as (n, heads, 1), the state's slots
    as rows of the pages, the windows' slots flat, out's rows [0]."""
    call, _ = vllm_spec_call()
    FUSED_RECURRENT_KDA(**call)
    ((args, kwargs),) = spec_op.calls
    qkv, raw_g, raw_beta, a_log, g_bias, state_cache, state_indices, accepted = args
    assert qkv.shape == (6, 3 * HEADS, DIM) and qkv.stride() == (3 * HEADS * DIM, DIM, 1)
    assert qkv.data_ptr() == call["q"].data_ptr()
    assert torch.equal(qkv[:, HEADS : 2 * HEADS], call["k"][0]) and torch.equal(
        qkv[:, 2 * HEADS :], call["v"][0]
    )
    assert raw_g.data_ptr() == call["raw_g"].data_ptr() and raw_beta.stride() == (PROJ_ROW, 1, 1)
    assert state_cache.shape == (SPEC_SLOTS, HEADS * DIM, DIM)
    assert state_cache.data_ptr() == call["initial_state"].data_ptr()
    assert state_indices.shape == (6,) and state_indices.data_ptr() == call["ssm_state_indices"].data_ptr()
    assert accepted.data_ptr() == call["num_accepted_tokens"].data_ptr()
    assert kwargs["out"].data_ptr() == call["out"].data_ptr() and kwargs["out"].shape == (6, HEADS, DIM)
    assert kwargs["storage"] == "strided_rows" and kwargs["scale"] == DIM**-0.5


def test_the_speculative_operands_are_a_point_of_the_contract(spec_op):
    call, _ = vllm_spec_call(accepted=(1, 2, 3), window=4)
    FUSED_RECURRENT_KDA(**call)
    ((args, kwargs),) = spec_op.calls
    contract = ContractRegistry.default().get("kimi_k3_kda_decode_spec@1.0")
    bound = OP_PARAMETERS.bind(*args, **kwargs)  # the api's parameters
    bound.apply_defaults()
    codec = FastKeyCodec.from_contract(contract)
    key = FastKeyFnGenerator(codec, None).generate()(dict(bound.arguments))
    assert key is not None
    point = codec.to_point(key)
    assert point.axes == {
        "n_seqs": 3,
        "n_tokens": 12,
        "n_slots": SPEC_SLOTS,
        "n_heads": HEADS,
        "head_dim": DIM,
    }


def test_without_out_the_kept_rows_are_returned(spec_op):
    """A batch mixing speculative and other sequences passes no out: the rows the route keeps, which vLLM scatters
    right away, the same ones at the next call."""
    call, _ = vllm_spec_call()
    call["out"] = None
    out, _ = FUSED_RECURRENT_KDA(**call)
    again, _ = FUSED_RECURRENT_KDA(**call)
    assert out.shape == (1, 6, HEADS, DIM) and out.data_ptr() == again.data_ptr()


def test_block_table_rows_are_handed_over_dense(spec_op):
    """vLLM's eager batches name the windows' slots by the first window columns of block table rows: copied dense."""
    call, _ = vllm_spec_call(table_width=8)
    FUSED_RECURRENT_KDA(**call)
    handed = spec_op.calls[0][0][6]
    assert handed.is_contiguous() and torch.equal(handed, call["ssm_state_indices"].reshape(-1))


def unpacked(call):
    call["q"], call["k"], call["v"] = (x.clone() for x in (call["q"], call["k"], call["v"]))


def mixed_batch_decodes(call):
    """kda.py's other call: the plain decodes of a batch with prefills, one slot a token, no accepted counts."""
    call["ssm_state_indices"] = call["ssm_state_indices"][:, 0].contiguous()
    call["num_accepted_tokens"] = None
    call["uniform_sequence_length"] = None


@pytest.mark.parametrize(
    "change",
    [
        mixed_batch_decodes,
        lambda c: c.update(uniform_sequence_length=None),
        lambda c: c.update(fuse_gate=False),
        lambda c: c.update(lower_bound=None),
        unpacked,
        lambda c: c.update(uniform_sequence_length=2),
        lambda c: c.update(ssm_state_indices=c["ssm_state_indices"][:, :2], uniform_sequence_length=3),
        lambda c: c.update(ssm_state_indices=c["ssm_state_indices"].long()),
        lambda c: c.update(num_accepted_tokens=c["num_accepted_tokens"][:1]),
        lambda c: c.update(out=torch.empty(1, 6, HEADS, DIM, dtype=torch.bfloat16).transpose(2, 3)),
        lambda c: c.update(dt_bias=None),
    ],
    ids=[
        "mixed_batch_decodes",
        "uneven_windows",
        "unfused_gate",
        "softplus_gate",
        "unpacked_qkv",
        "windows_mismatch",
        "slots_narrower_than_window",
        "int64_slots",
        "fewer_accepted_counts",
        "out_not_dense",
        "no_bias",
    ],
)
def test_what_no_speculative_contract_states_goes_back_to_vllm(monkeypatch, change):
    monkeypatch.setattr(api, "kimi_k3_kda_decode_spec", unasked)
    call, _ = vllm_spec_call()
    change(call)
    assert FUSED_RECURRENT_KDA(**call) is FallbackReason.OUT_OF_CONTRACT


# the whole layer's route keeps, for the process, the op's answer by Point: every test asks at a request count of its
# own, so that none meets what another left
REQUESTS = itertools.count(3)
LAYER_WINDOW = 3


class KimiK3DeltaAttention:
    """vLLM's KDA layer as the route reads it (the route checks its caller's class by this name's import)."""


class CoreOp:
    """kimi_k3_kda_core as the route sees it: what its dispatcher answers (``reason``), and the state pools (their
    addresses) it was asked about and served, the output rows it was handed returned."""

    def __init__(self):
        self.reason, self.asked, self.calls = None, [], []

    def fallback_reason(self, **call):
        self.asked.append(call["states"].data_ptr())
        return self.reason

    def __call__(self, **call):
        self.calls.append(call["states"].data_ptr())
        return call["core"]


def kda_layer(n_seqs, extra_pitch=0, heads=HEADS):
    """A layer of ``heads`` heads in a verify step of ``n_seqs`` windows of LAYER_WINDOW, its state pool's slots
    ``extra_pitch`` bf16 words past their rows apart, and the metadata vLLM hands it."""
    width, state_len = heads * DIM, LAYER_WINDOW + 2
    channels, slots = 3 * width, n_seqs * LAYER_WINDOW + 1
    pitch = heads * (3 * state_len + 2 * DIM) * DIM + extra_pitch
    pool = torch.zeros(slots * pitch, dtype=torch.bfloat16)
    conv_state = pool.as_strided((slots, state_len, channels), (pitch, channels, 1))
    recurrent = pool.view(torch.float32).as_strided(
        (slots, heads, DIM, DIM), (pitch // 2, DIM * DIM, DIM, 1), state_len * channels // 2
    )
    layer = KimiK3DeltaAttention()
    layer.__dict__.update(
        prefix=f"layers.{n_seqs}.self_attn",
        use_aiter_decode=True,
        local_num_heads=heads,
        head_dim=DIM,
        conv_size=4,
        in_proj_padding=16 - heads,  # the in-projection's row padded to 16 columns
        conv1d=SimpleNamespace(weight=torch.zeros(channels, 1, 4), bias=None),
        f_b_proj=SimpleNamespace(weight=torch.zeros(width, DIM, dtype=torch.bfloat16), bias=None),
        o_norm=SimpleNamespace(weight=torch.ones(DIM, dtype=torch.bfloat16), eps=1e-5, activation="sigmoid"),
        gate_lower_bound=-5.0,
        A_log=torch.zeros(heads),
        dt_bias=torch.zeros(width),
        kv_cache=(conv_state, recurrent),
        in_projected=[],
        in_proj_qkvgfab=lambda x: (
            layer.in_projected.append(x)
            or torch.zeros(x.shape[0], 4 * width + DIM + 16, dtype=torch.bfloat16),
        ),
        o_proj=lambda core: (("o_proj", core),),
    )
    n_tokens = n_seqs * LAYER_WINDOW
    metadata = SimpleNamespace(
        num_prefills=0,
        num_decodes=0,
        num_spec_decodes=n_seqs,
        spec_sequence_masks=torch.ones(n_seqs, dtype=torch.bool),
        spec_state_indices_tensor=torch.arange(1, n_tokens + 1, dtype=torch.int32).view(n_seqs, LAYER_WINDOW),
        num_accepted_tokens=torch.ones(n_seqs, dtype=torch.int32),
        uniform_spec_sequence_length=LAYER_WINDOW,
        num_actual_tokens=n_tokens,
    )
    return layer, metadata, torch.zeros(n_tokens, 64, dtype=torch.bfloat16)


@pytest.fixture
def core_op(monkeypatch):
    """The op, vLLM's KDA module and its forward context as the layer's route imports them; the step's metadata by
    layer name (``core_op.metadata``)."""
    fake = CoreOp()
    fake.metadata = {}
    kda = types.ModuleType("vllm.models.kimi_k3.amd.kda")
    kda.KimiK3DeltaAttention = KimiK3DeltaAttention
    context = types.ModuleType("vllm.forward_context")
    context.get_forward_context = lambda: SimpleNamespace(attn_metadata=fake.metadata)
    vllm = types.ModuleType("vllm")
    vllm.envs = types.ModuleType("vllm.envs")
    for module in (vllm, vllm.envs, kda, context):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(core_api, "kimi_k3_kda_core", fake)
    return fake


def test_slots_the_kernel_cannot_address_go_back_before_the_op_is_asked(core_op):
    """A pool whose slots lie 4 bytes off 16 apart (float32 states still on their words): vLLM's layer runs it,
    before the dispatcher is asked or the in-projection runs."""
    layer, metadata, hidden = kda_layer(next(REQUESTS), extra_pitch=2)
    core_op.metadata[layer.prefix] = metadata
    assert KDA_LAYER(layer, hidden, None) is FallbackReason.OUT_OF_CONTRACT
    assert core_op.asked == [] and core_op.calls == [] and layer.in_projected == []


@pytest.mark.parametrize("aiter_reads_strided_states", [False, True])
def test_a_step_vllm_takes_off_aiters_fused_decode_goes_back_before_the_op_is_asked(
    core_op, aiter_reads_strided_states
):
    """vLLM 0.35.0 keeps aiter's fused decode off a layer whose recurrent states are not whole rows of 128 floats
    apart unless aiter says it reads such states (``aiter_supports_strided_state``): it runs its own HIP decode,
    which the op was not measured against, and the step stays vLLM's. Where aiter reads them the op serves."""
    n_seqs = next(REQUESTS)
    layer, metadata, hidden = kda_layer(n_seqs, extra_pitch=8)
    layer.aiter_supports_strided_state = aiter_reads_strided_states
    core_op.metadata[layer.prefix] = metadata
    out = KDA_LAYER(layer, hidden, None)
    if aiter_reads_strided_states:
        assert out[0] == "o_proj" and core_op.calls == [layer.kv_cache[0].data_ptr()]
    else:
        assert out is FallbackReason.OUT_OF_CONTRACT
        assert core_op.asked == [] and core_op.calls == [] and layer.in_projected == []


def test_a_layers_own_decline_is_not_kept_for_the_next_layer(core_op):
    """The dispatcher's OUT_OF_CONTRACT reads the layer's own tensors (their strides and addresses): the next layer of
    the same shape is asked again, and served."""
    n_seqs = next(REQUESTS)
    first, second = kda_layer(n_seqs), kda_layer(n_seqs)
    core_op.metadata[first[0].prefix] = first[1]
    core_op.reason = FallbackReason.OUT_OF_CONTRACT
    assert KDA_LAYER(first[0], first[2], None) is FallbackReason.OUT_OF_CONTRACT
    core_op.reason = None
    out = KDA_LAYER(second[0], second[2], None)
    pools = [layer.kv_cache[0].data_ptr() for layer in (first[0], second[0])]
    assert core_op.asked == pools and core_op.calls == pools[1:]
    assert out[0] == "o_proj" and out[1].shape == (n_seqs * LAYER_WINDOW, HEADS * DIM)
    assert first[0].in_projected == [] and len(second[0].in_projected) == 1


def test_a_points_decline_is_kept(core_op):
    """NO_WORKLOAD is the Point's (rows, requests, window, heads, a slot's rows): asked once, kept for every layer."""
    n_seqs = next(REQUESTS)
    core_op.reason = FallbackReason.NO_WORKLOAD
    for layer, metadata, hidden in (kda_layer(n_seqs), kda_layer(n_seqs)):
        core_op.metadata[layer.prefix] = metadata
        assert KDA_LAYER(layer, hidden, None) is FallbackReason.NO_WORKLOAD
        assert layer.in_projected == []
    assert len(core_op.asked) == 1 and core_op.calls == []


# Kimi-K3.1's metadata of a speculative-decode batch on its image (GDNAttentionMetadataBuilder.build, which the KDA
# builder calls, to kimi_k3_kda_spec_meta): the builds that stay vLLM's, each decided on the host before the op is
# asked and before anything is written

META_BUILD = "vllm.v1.attention.backends.gdn_attn.GDNAttentionMetadataBuilder.build"
(BUILD,) = (declared.route for declared in hook.routes() if declared.callee == META_BUILD)


def test_the_metadata_route_is_on_the_kimi_k31_image_alone():
    """What it replaces is in vLLM's Kimi-K3.1-Pro image and in no release: on any other vLLM it is not hooked."""
    (declared,) = (declared for declared in hook.routes() if declared.callee == META_BUILD)
    assert declared.versions == ("0.0.0+kk31.020490a.rocm100.rocm100",)


def spec_builder(mode="align", **changes):
    cache_config = SimpleNamespace(mamba_cache_mode=mode)
    builder = dict(
        use_spec_decode=True,
        vllm_config=SimpleNamespace(cache_config=cache_config),
        decode_cudagraph_max_bs=4,
    )
    return SimpleNamespace(**builder | changes)


@pytest.mark.parametrize(
    ("builder", "drafts"),
    [
        (spec_builder(use_spec_decode=False), [4]),
        (spec_builder(), None),
        (spec_builder(mamba_aligned_state_indices=torch.zeros(1)), [4]),
        (spec_builder(mode="all"), [4]),
        (spec_builder(), [-1]),
        (spec_builder(), [4, 4, 4, 4, 4]),
    ],
    ids=[
        "no_speculative_decoding",
        "no_draft_counts",
        "precomputed_state_indices",
        "another_mamba_cache_mode",
        "no_speculative_row",
        "more_requests_than_the_graphs_buffers",
    ],
)
def test_a_metadata_build_that_is_no_staged_speculative_batch_goes_back_to_vllm(monkeypatch, builder, drafts):
    monkeypatch.setattr(meta_api, "kimi_k3_kda_spec_meta", unasked)
    requests = len(drafts or [4])
    batch = SimpleNamespace(query_start_loc_cpu=torch.arange(requests + 1) * 5, num_reqs=requests)
    drafts = None if drafts is None else torch.tensor(drafts)
    accepted = torch.ones(requests, dtype=torch.int32)
    assert BUILD(builder, 0, batch, accepted, drafts) is FallbackReason.OUT_OF_CONTRACT


def staged_spec_batch(monkeypatch, requests=2, window=5, slots=5):
    """A batch of speculative decodes vLLM stages for a full graph, its builder's five buffers, and vLLM's metadata
    class where the route reads it."""
    gdn = ModuleType("vllm.v1.attention.backends.gdn_attn")
    gdn.GDNAttentionMetadata = SimpleNamespace
    monkeypatch.setitem(sys.modules, gdn.__name__, gdn)
    rows = requests * window
    monkeypatch.setattr(meta_api, "stage_spec_decode", lambda builder, *counts: True)
    monkeypatch.setattr(meta_api, "adaptive_verification", lambda builder: False)
    builder = spec_builder(
        num_spec=slots - 1,
        kv_cache_spec=SimpleNamespace(num_speculative_blocks=slots - 1, block_size=64),
        spec_state_indices_tensor=torch.zeros(4, slots, dtype=torch.int32),
        spec_sequence_masks=torch.zeros(4, dtype=torch.bool),
        spec_token_indx=torch.zeros(32, dtype=torch.int32),
        spec_query_start_loc=torch.zeros(5, dtype=torch.int32),
        num_accepted_tokens=torch.zeros(4, dtype=torch.int32),
        non_spec_token_indx=torch.zeros(32, dtype=torch.int32),
    )
    offsets = torch.arange(requests + 1, dtype=torch.int32) * window
    batch = SimpleNamespace(
        query_start_loc_cpu=offsets,
        query_start_loc=offsets.clone(),
        num_reqs=requests,
        num_actual_tokens=rows,
        block_table_tensor=torch.zeros(requests, 8, dtype=torch.int32),
        seq_lens=torch.full((requests,), 100, dtype=torch.int32),
    )
    return builder, batch, torch.ones(requests, dtype=torch.int32), torch.full((requests,), window - 1)


@pytest.mark.parametrize("reason", [None, FallbackReason.NOT_MEASURED], ids=["served", "the_op_declines"])
def test_a_staged_speculative_batchs_metadata_is_the_ops_into_vllms_buffers(monkeypatch, reason):
    """Served: the op gets the batch's rows of vLLM's four tensors and of the builder's five buffers, and vLLM the
    metadata of those buffers. Declined: the op's reason, which sends the build back to vLLM."""
    calls = []
    monkeypatch.setattr(meta_api, "kimi_k3_kda_spec_meta", lambda *a, **k: calls.append((a, k)) or reason)
    builder, batch, accepted, drafts = staged_spec_batch(monkeypatch)
    built = BUILD(builder, 0, batch, accepted, drafts)
    ((args, kwargs),) = calls
    given = (batch.block_table_tensor, batch.seq_lens, batch.query_start_loc, accepted)
    staged = (builder.spec_state_indices_tensor, builder.spec_sequence_masks, builder.spec_token_indx)
    assert [a.data_ptr() for a in args[:7]] == [t.data_ptr() for t in (*given, *staged)]
    assert [tuple(a.shape) for a in args] == [(2, 8), (2,), (3,), (2,), (2, 5), (2,), (10,), (3,), (2,)]
    assert kwargs == {"block_size": 64}
    if reason is not None:
        assert built is reason
        return
    assert (built.num_spec_decodes, built.num_spec_decode_tokens, built.num_decodes) == (2, 10, 0)
    assert built.spec_token_indx is args[6] and built.uniform_spec_sequence_length == 5
