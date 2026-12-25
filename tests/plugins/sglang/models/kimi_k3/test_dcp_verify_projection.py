# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The value projection ahead of the gated DCP verify exchange (Kimi-K3, DCP8), driven through the absorbed core's
route on stand-ins of sglang's modules: mla_v_project_lse writes the exchange's part and LSEs in one launch;
mla_v_project, which reads dense partials only, writes the part with the LSEs handed over beside it, on a verify
sglang does not pad; and where neither takes the call sglang's torch.bmm does. Every way the exchange receives the
same projection and LSEs, and the pending gate."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.kimi_k3 import api

TARGET = "sglang.srt.models.kimi_k3.KimiK3MLAAttention.forward_absorb_rocm_core"
(CORE,) = (declared.route for declared in hook.routes() if declared.target == TARGET)

# K3's heads: 96 gathered ones, which sglang pads to 128 for a verify of more than 6 tokens a request
RANKS, LOCAL, LATENT, ROPE, V = 8, 12, 16, 4, 6
HEADS = RANKS * LOCAL
PADDED_HEADS = 128


def projected(attn_output, weights):
    """torch.bmm of every head's rows with its value weights [heads, LATENT, V], as [rows, heads, V]."""
    return torch.bmm(attn_output.transpose(0, 1), weights).transpose(0, 1)


class ProjectionOp:
    """mla_v_project or mla_v_project_lse as a stand-in: the calls handed to it, ``declines`` what a call returns in
    place of running. ``dense_only`` is mla_v_project's one layout, row_major: it declines partials that are not
    dense."""

    def __init__(self, dense_only=False):
        self.declines, self.calls, self.dense_only = None, [], dense_only

    def __call__(self, **operands):
        self.calls.append(operands)
        if self.declines is not None:
            return self.declines
        if self.dense_only and not operands["attn_output"].is_contiguous():
            return FallbackReason.OUT_OF_CONTRACT
        operands["output"].copy_(projected(operands["attn_output"], operands["w_vc"].transpose(1, 2)))
        if "lse_out" in operands:
            operands["lse_out"].copy_(operands["lse"])
        return {}


class Exchange:
    """kimi_k3_dcp_verify_exchange as a stand-in: what each launch read, and ones for its merged values."""

    def __init__(self):
        self.read = []

    def fallback_reason(self, **call):
        return None

    def __call__(self, **call):
        self.read.append({name: call[name].clone() for name in ("part", "lse", "gate")})
        return call["out"].fill_(1)


class Backend:
    def __init__(self, rows, kernel_heads):
        self.forward_metadata = SimpleNamespace(
            use_asm_cprr_verify=True,
            cprr_kernel_heads=kernel_heads if kernel_heads != HEADS else None,
            cprr_empty_rows=torch.zeros(rows, dtype=torch.bool),
        )


class Attention:
    """A Kimi-K3 MLA attention stand-in on DCP8: its rank's value weights, and a verify whose partials and LSEs are
    the leading heads of rows of the verify kernel's head count, as sglang slices them where it pads that count."""

    def __init__(self, rows, layer=0, kernel_heads=PADDED_HEADS):
        generator = torch.Generator().manual_seed(1000 * rows + layer)
        draw = lambda *shape: torch.randn(shape, generator=generator).to(torch.bfloat16)
        self.current_attention_backend, self.dcp_size, self.next_skip_topk = "aiter", RANKS, None
        self.use_deep_gemm_bmm, self.w_scale, self.use_output_gate = False, 1.0, True
        self.num_local_heads, self.kv_lora_rank, self.qk_rope_head_dim = LOCAL, LATENT, ROPE
        self.weights = draw(HEADS, LATENT, V)
        self.w_vc = self.weights[:LOCAL].clone()

        def o_proj(x):
            # sglang's wrapper applies a gate still pending
            self.pending_at_o_proj = self._gate_hidden_states is not None
            self._gate_hidden_states = None
            return x, None

        o_proj.weight = torch.zeros(1, dtype=torch.bfloat16)
        self.o_proj = o_proj
        self.attn_mqa = SimpleNamespace(layer_id=3)
        self.kernel_heads = kernel_heads
        self.partials = draw(rows, kernel_heads, LATENT)[:, :HEADS]
        self.lse = torch.randn((rows, kernel_heads), generator=generator)[:, :HEADS]
        self.gate = draw(rows, LOCAL * V)
        self._gate_hidden_states = None

    def is_dcp_mla_decode_phase(self, forward_batch):
        return True

    def attn_mqa_for_dcp_decode(self, q, k, k_nope, forward_batch, save_kv_cache):
        return self.partials, self.lse

    def _compute_output_gate(self, hidden_states):
        return hidden_states

    def _dcp_project_before_merge(self):
        return True

    def _dcp_project_partials(self, attn_output):
        return attn_output


@pytest.fixture
def step(monkeypatch):
    """``step(attn)``: one DCP target verify of ``attn`` through the route, eager or in a graph capture; what the
    exchange read, or None where sglang's exchange ran. The two projection ops and the exchange are stand-ins on
    it."""
    capturing = [False]
    both, projection, exchange = ProjectionOp(), ProjectionOp(dense_only=True), Exchange()
    backends = {}

    def module(name, **attrs):
        stand_in = ModuleType(name)
        stand_in.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, stand_in)
        return stand_in

    srt = "sglang.srt"
    methods = f"{srt}.models.deepseek_common.attention_forward_methods"
    rocm = module(
        f"{methods}.forward_mla_rocm",
        _use_aiter=True,
        _SGLANG_EXPERIMENTAL_LORA_OPTI=False,
        is_kv_b_lora_active=lambda attn: False,
    )
    module(methods, forward_mla_rocm=rocm)
    module(f"{methods}.forward_mha", resolve_attn_backend=lambda batch: backends[batch.rows])
    module(f"{srt}.models.deepseek_common.utils", FORWARD_ABSORB_CORE_ATTENTION_BACKENDS=("trtllm_mla",))
    aiter_backend = module(f"{srt}.layers.attention.aiter_backend", fp8_dtype=torch.float8_e4m3fn)
    module(f"{srt}.layers.attention", aiter_backend=aiter_backend)
    module(f"{srt}.layers.logits_processor", get_in_autotune_dummy_run=lambda: False)

    def dcp_a2a_lse_reduce(projected_partials, lse, group, **kwargs):
        return torch.zeros(projected_partials.shape[0], LOCAL, V, dtype=torch.bfloat16)

    module(f"{srt}.layers.dcp", cp_lse_ag_out_rs_mla=None, dcp_a2a_lse_reduce=dcp_a2a_lse_reduce)
    module(f"{srt}.layers.dcp.layout", is_mla_dcp_lse_base_on_e=lambda backend: True)
    module(f"{srt}.mem_cache.memory_pool", KVWriteLoc=SimpleNamespace(for_batch=lambda batch: None))
    store = SimpleNamespace(store_mla=lambda *args: None)
    module(
        f"{srt}.model_executor.forward_context",
        get_kv_layers=lambda: SimpleNamespace(layer=lambda layer_id: store),
    )
    group = SimpleNamespace(ranks=list(range(RANKS)), world_size=RANKS)
    parallel = SimpleNamespace(dcp_comm_backend="a2a", dcp_group=group)
    module(f"{srt}.runtime_context", get_parallel=lambda: parallel)

    weights = {}

    def all_gather_into_tensor(out, mine):
        out.copy_(weights["group"])

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: RANKS)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", all_gather_into_tensor)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])
    monkeypatch.setattr(api, "sglang_version", lambda: "1.0.0")
    monkeypatch.setattr(api, "kimi_k3_dcp_verify_exchange", exchange)
    monkeypatch.setattr(api, "mla_v_project_lse", both)
    monkeypatch.setattr(api, "mla_v_project", projection)

    def run(attn, in_capture=False):
        capturing[0] = in_capture
        rows = attn.partials.shape[0]
        weights["group"] = attn.weights
        backends[rows] = Backend(rows, attn.kernel_heads)
        batch = SimpleNamespace(rows=rows, forward_mode=SimpleNamespace(is_target_verify=lambda: True))
        q = torch.zeros(rows, attn.kernel_heads, LATENT + ROPE, dtype=torch.float8_e4m3fn)
        api.hand_mla_front(attn, q, attn.gate)
        k = torch.zeros(rows, 1, LATENT, dtype=torch.bfloat16)
        launches = len(exchange.read)
        out = CORE(attn, q[..., :ROPE], k[..., :ROPE], q, k, batch, None, None, None, None)
        if len(exchange.read) == launches:
            assert torch.equal(out, torch.zeros(rows, LOCAL * V, dtype=torch.bfloat16))
            return None
        assert torch.equal(out, torch.ones(rows, LOCAL * V, dtype=torch.bfloat16))
        assert not attn.pending_at_o_proj, "a gate the exchange took is applied again by o_proj"
        return exchange.read[-1]

    return SimpleNamespace(run=run, both=both, projection=projection)


def check_read(read, attn):
    """The exchange read every head's projection, the verify's LSEs and the gate."""
    torch.testing.assert_close(read["part"], projected(attn.partials, attn.weights), rtol=0, atol=0)
    assert torch.equal(read["lse"], attn.lse)
    assert torch.equal(read["gate"], attn.gate.view(read["gate"].shape))


# each test its own rows: the route serves an eager call of a row count once a process, the captured ones every time


def test_one_launch_projects_and_hands_over_the_lses(step):
    attn = Attention(rows=37)
    check_read(step.run(attn), attn)
    check_read(step.run(attn, in_capture=True), attn)
    first, again = step.both.calls
    assert first["storage"] == "strided_rows" and not first["attn_output"].is_contiguous()
    assert first["w_vc"] is again["w_vc"] and first["w_vc"].is_contiguous()
    assert torch.equal(first["w_vc"], attn.weights.transpose(1, 2))
    assert not step.projection.calls


def test_without_the_fused_op_a_dense_verify_takes_the_projection_and_the_lses_go_beside_it(step):
    step.both.declines = FallbackReason.NOT_WARMED
    attn = Attention(rows=41, kernel_heads=HEADS)
    check_read(step.run(attn), attn)
    (handed,) = step.projection.calls
    assert "lse" not in handed and torch.equal(handed["w_vc"], attn.weights.transpose(1, 2))
    assert handed["attn_output"].is_contiguous()


def test_without_the_fused_op_a_padded_verify_is_projected_by_sglangs_bmm(step, monkeypatch):
    step.both.declines = FallbackReason.NOT_WARMED
    attn = Attention(rows=43)
    products, bmm = [], torch.bmm

    def counted(*args, **kwargs):
        products.append(args)
        return bmm(*args, **kwargs)

    monkeypatch.setattr(torch, "bmm", counted)
    read = step.run(attn)
    assert len(step.projection.calls) == 1 and len(products) == 1, "the route's one product is torch.bmm's"
    check_read(read, attn)


def test_rows_neither_op_takes_are_projected_by_sglangs_bmm(step):
    step.both.declines = step.projection.declines = FallbackReason.NO_WORKLOAD
    attn = Attention(rows=47)
    check_read(step.run(attn), attn)
    assert len(step.both.calls) == len(step.projection.calls) == 1


def test_every_layers_captured_step_takes_the_fused_op_though_one_layers_eager_exchange_was_served(step):
    layers = [Attention(rows=59, layer=layer) for layer in range(3)]
    check_read(step.run(layers[0]), layers[0])
    for attn in layers[1:]:
        assert step.run(attn) is None, "an eager exchange of rows already served is sglang's"
    step.both.calls.clear()
    for attn in layers:
        check_read(step.run(attn, in_capture=True), attn)
    assert len(step.both.calls) == len(layers) and not step.projection.calls
    for call, attn in zip(step.both.calls, layers, strict=True):
        assert torch.equal(call["w_vc"], attn.weights.transpose(1, 2))
