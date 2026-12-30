# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The order Kimi-K3's row-sharded prefill MoE tail launches in (``KimiK3MoEHipMixin._forward_fused_hip``'s route):
which blocks it takes, where the shared sums' reduce-scatter starts among the routed experts' launches, and that the
tail gets what sglang's order gives it."""

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.plugins.sglang import hook

k3 = importlib.import_module("aklr.plugins.sglang.models.kimi_k3.api")
ROUTE = {declared.target: declared.route for declared in hook.routes()}[
    "sglang.srt.models.kimi_k3.KimiK3MoE._forward_fused_hip"
]
HIDDEN, LATENT, GATE, TP = 8, 4, 6, 8
SIDE = object()
BF16 = torch.bfloat16
RESIDUAL = torch.zeros(1024, 2)  # a rank's rows of a residual, as the gate reads it
DOWN_WEIGHT = torch.arange(GATE * HIDDEN, dtype=torch.float32).reshape(GATE, HIDDEN).to(BF16) / 64


def _stub(monkeypatch, name: str, **members) -> None:
    module = ModuleType(name)
    module.__dict__.update(members)
    monkeypatch.setitem(sys.modules, name, module)


def _sglang(monkeypatch, *, side, group, **moe_module):
    """The sglang modules the gate and the route read, and no runtime fallback."""
    _stub(monkeypatch, "sglang.srt.models.kimi_k3_amd.moe", _eager_side_stream=lambda: side, **moe_module)
    _stub(monkeypatch, "sglang.srt.models.kimi_k3_amd", moe=sys.modules["sglang.srt.models.kimi_k3_amd.moe"])
    _stub(monkeypatch, "sglang.srt.runtime_context", get_parallel=lambda: SimpleNamespace(tp_group=group))
    monkeypatch.setattr(k3.moe_blocks, "runtime_falls_back", lambda: False)


def _hidden(rows: int) -> torch.Tensor:
    return (torch.arange(rows * HIDDEN).reshape(rows, HIDDEN) % 13).to(BF16)


@pytest.fixture
def run(monkeypatch):
    """The route on a stand-in MoE block: ``run(rows)`` returns (its launches in order, what the tail was handed,
    what each reduce-scatter was handed)."""

    def go(rows, *, defer_cast=True, routed_dense=True):
        launches, scattered = [], {}

        def step(name, result):
            def launch(*args, **kwargs):
                launches.append(name)
                return result(*args, **kwargs)

            return launch

        def situ_and_mul(gate_up, _, beta, linear_beta, cast):
            source, out = cast
            out.copy_(source)
            return (gate_up * beta).to(BF16)

        def gemm(x, weight, out=None):
            out.copy_((x.float() @ weight.float()).to(out.dtype))

        def run_on_side(stream, work):
            assert stream is SIDE
            launches.append("side<")
            work()
            launches.append(">side")

        def reduce_scatter(output, input):
            name = "shared" if input.shape[1] == HIDDEN else "latent"
            launches.append(f"reduce-scatter-{name}")
            scattered[name] = input.clone()
            output.copy_(input[: output.shape[0]] * TP)

        def expert_reduce(y, weights, pos, out, chunk_cols):
            assert chunk_cols == 512
            out.copy_(y[:, :LATENT].to(out.dtype) * 2)

        def forward_routed(hidden_states, router_logits, routed_input, latent):
            latent.copy_(routed_input[:, :LATENT].to(latent.dtype) * 2)

        def fused_front(hidden_states, cast_routed=True):
            routed = hidden_states[:, :LATENT].float() + 1
            if cast_routed:
                routed = routed.to(BF16)
            if not routed_dense:
                routed = torch.cat([routed, routed], 1)[:, :LATENT]
            return hidden_states[:, :GATE].float(), hidden_states[:, :3], routed

        _sglang(
            monkeypatch,
            side=SIDE,
            group=SimpleNamespace(ca_comm=None, reduce_scatter_tensor=reduce_scatter),
            _vector_aligned=lambda tensor: True,
            _run_on_side_stream=run_on_side,
        )
        _stub(monkeypatch, "sglang.kernels.ops.activation", situ_and_mul=step("shared-situ", situ_and_mul))
        _stub(monkeypatch, "sglang.srt.models.kimi_k3", _k3_bf16_gemm=step("shared-down", gemm))
        _stub(
            monkeypatch,
            "sglang.kernels.ops.moe.k3_a8w4_gfx950",
            _DOWN_SEG_BLOCKS=8,
            _Y_CHUNK_COLS=512,
            _module=lambda: SimpleNamespace(reduce=step("expert-reduce", expert_reduce)),
            _sort_routes=step("sort", lambda topk_ids, weights, **kwargs: (topk_ids, topk_ids, topk_ids)),
            quant_mxfp8=step("quant", lambda x: (x, x)),
            _gateup=step("gateup", lambda a, *args, **kwargs: (a, a)),
            _down=step("down", lambda inter, *args, **kwargs: (inter, inter)),
            pick_block_m=lambda num_tokens, top_k, num_experts: 64,
        )
        monkeypatch.setattr(
            torch.cuda, "current_stream", lambda: SimpleNamespace(wait_stream=step("join", lambda s: 0))
        )

        def act_fn(gate_up):
            launches.append("shared-situ")
            return (gate_up * 4).to(BF16)

        topk = step(
            "topk",
            lambda hidden_states, router_logits: SimpleNamespace(
                topk_ids=torch.zeros(rows, 2, dtype=torch.int64), topk_weights=torch.ones(rows, 2)
            ),
        )
        weight = torch.zeros(3, 2)
        config = SimpleNamespace(gemm1_alpha=1.0, gemm1_clamp_limit=1.0)
        moe = SimpleNamespace(
            tp_size=TP,
            moe_hidden_size=LATENT,
            shared_experts=SimpleNamespace(
                act_fn=SimpleNamespace(beta=4.0, linear_beta=25.0) if defer_cast else act_fn,
                down_proj=SimpleNamespace(weight=DOWN_WEIGHT),
            ),
            _row_sharded_tail_eligible=lambda num_tokens, has_prefix: True,
            _row_stream=False,
            _defer_routed_cast_eligible=defer_cast,
            _fused_front=step("front", fused_front),
            _forward_routed=step("routed-experts", forward_routed),
            _row_tail=step(
                "tail", lambda latent, shared, num_tokens, prefix_sum: (latent, shared, num_tokens)
            ),
            _a8w4_moe_min_tokens=4096,
            _a8w4_moe_max_tokens=100_000,
            topk=topk,
            experts=SimpleNamespace(
                w13_weight=weight,
                w13_weight_scale=weight,
                w2_weight=weight,
                w2_weight_scale=weight,
                moe_runner_config=config,
            ),
        )
        prefix = torch.zeros(2, HIDDEN, dtype=BF16)  # this rank's rows of the residual
        out = ROUTE(moe, _hidden(rows), prefix_sum=prefix)
        return launches, out, scattered

    return go


def _sglangs_sums(rows: int, defer_cast: bool):
    """The latent and shared partial sums of the stand-in block in sglang's order, on rows padded to TP."""
    hidden = _hidden(rows)
    padded = -(-rows // TP) * TP
    latent, shared = torch.zeros(padded, LATENT, dtype=BF16), torch.zeros(padded, HIDDEN, dtype=BF16)
    latent[:rows] = (hidden[:, :LATENT].float() + 1).to(BF16) * 2
    act = (hidden[:, :GATE].float() * 4).to(BF16)
    shared[:rows] = (act.float() @ DOWN_WEIGHT.float()).to(BF16)
    return latent, shared


@pytest.mark.parametrize("defer_cast", [True, False])
def test_the_shared_reduce_scatter_starts_on_the_side_stream_once_the_gate_up_gemm_is_launched(
    run, defer_cast
):
    launches, _, _ = run(8192, defer_cast=defer_cast)
    assert launches == [
        "front",
        "shared-situ",
        "shared-down",
        "topk",
        "sort",
        "quant",
        "gateup",
        "side<",
        "reduce-scatter-shared",
        ">side",
        "down",
        "expert-reduce",
        "reduce-scatter-latent",
        "join",
        "tail",
    ]


def test_a_routed_input_the_a8w4_gemms_do_not_take_runs_sglangs_experts_whole(run):
    launches, _, _ = run(8192, defer_cast=False, routed_dense=False)
    assert launches[3:] == [
        "routed-experts",
        "side<",
        "reduce-scatter-shared",
        ">side",
        "reduce-scatter-latent",
        "join",
        "tail",
    ]


@pytest.mark.parametrize("defer_cast", [True, False])
@pytest.mark.parametrize("rows", [8192, 16384])
def test_the_tail_gets_the_sums_of_sglangs_order_bit_for_bit(run, rows, defer_cast):
    _, (latent_sum, shared_sum, num_tokens), scattered = run(rows, defer_cast=defer_cast)
    latent, shared = _sglangs_sums(rows, defer_cast)
    assert num_tokens == rows
    for got, want in ((scattered["latent"], latent), (scattered["shared"], shared)):
        assert torch.equal(got.view(torch.uint16), want.view(torch.uint16))
    for got, want in ((latent_sum, latent), (shared_sum, shared)):
        own = want[: want.shape[0] // TP] * TP
        assert torch.equal(got.view(torch.uint16), own.view(torch.uint16))


def _gate_moe(cls=SimpleNamespace, **changed):
    fields = {
        "_row_sharded_tail_eligible": lambda num_tokens, has_prefix: has_prefix,
        "_row_stream": False,
        "_a8w4_moe_min_tokens": 4096,
        "_a8w4_moe_max_tokens": 100_000,
        "tp_size": TP,
    }
    return cls(**(fields | changed))


def _takes(moe, rows, prefix=RESIDUAL):
    return k3.tail_overlap_taken(moe, torch.empty(rows, HIDDEN, dtype=BF16, device="meta"), prefix)


class _HookedExperts(SimpleNamespace):
    """A block whose routed experts another hook replaces."""

    def _run_a8w4(self):
        raise AssertionError("not called")

    _run_a8w4.__wrapped__ = None


@pytest.fixture
def gate(monkeypatch):
    """``gate(...)`` sets what the gate reads of sglang: the side stream and AITER's answer for the shared sums."""
    asked = []

    def go(*, side=SIDE, aiter_takes=False):
        def should_custom_ar(shared_sums):
            asked.append(tuple(shared_sums.shape))
            return aiter_takes

        comm = SimpleNamespace(disabled=False, should_custom_ar=should_custom_ar)
        _sglang(monkeypatch, side=side, group=SimpleNamespace(ca_comm=comm))
        return asked

    return go


@pytest.mark.parametrize("rows", [8192, 16384])
def test_it_takes_blocks_of_the_measured_prefill_rows(gate, rows):
    gate()
    assert _takes(_gate_moe(), rows)


def test_it_asks_aiter_about_the_shared_sums_on_the_padded_rows(gate):
    asked = gate()
    assert _takes(_gate_moe(tp_size=3), 8192)
    assert asked == [(8193, HIDDEN)]


@pytest.mark.parametrize("rows", [1, 384, 4096, 8191, 8193, 16383, 16385, 32768])
def test_it_leaves_blocks_of_any_other_rows(gate, rows):
    gate()
    assert not _takes(_gate_moe(), rows)


@pytest.mark.parametrize(
    "rows, prefix, changed, sglang",
    [
        (8192, None, {}, {}),
        (8192, RESIDUAL, {"_row_front_on": True}, {}),
        (8192, RESIDUAL, {"_row_sharded_tail_eligible": lambda n, p: False}, {}),
        (8192, RESIDUAL, {}, {"side": None}),
        (8192, RESIDUAL, {}, {"aiter_takes": True}),
        (8192, RESIDUAL, {"cls": _HookedExperts}, {}),
        (8192, RESIDUAL, {"_a8w4_moe_min_tokens": None}, {}),
        (8192, RESIDUAL, {"_a8w4_moe_max_tokens": 4096}, {}),
    ],
    ids=[
        "no residual",
        "sharded front",
        "no row tail",
        "no side stream",
        "aiter takes it",
        "hooked experts",
        "no a8w4",
        "too many rows",
    ],
)
def test_it_leaves_the_block_to_sglang_otherwise(gate, rows, prefix, changed, sglang):
    gate(**sglang)
    assert not _takes(_gate_moe(**changed), rows, prefix)


def test_a_runtime_fallback_and_aklr_disable_switch_it_off(gate, monkeypatch):
    gate()
    monkeypatch.setattr(k3.moe_blocks, "runtime_falls_back", lambda: True)
    assert not _takes(_gate_moe(), 8192)
    monkeypatch.setattr(k3.moe_blocks, "runtime_falls_back", lambda: False)
    monkeypatch.setattr(k3.env, "disabled_contracts", lambda: frozenset({k3.TAIL_OVERLAP_ROUTE_ID}))
    assert not _takes(_gate_moe(), 8192)
