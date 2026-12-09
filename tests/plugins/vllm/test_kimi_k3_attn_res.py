# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's attention residual on vLLM to AKLR's kimi_k3_attn_res and kimi_k3_attn_res_fp8: what the route takes
and how it hands it over; and in a deferred step, a residual that reads a layer output left unreduced to
kimi_k3_attn_res_all_reduce (kimi_k3_attn_res_all_reduce_fp8 for an fp8 out)."""

from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.kimi_k3.attn_res import api
from aklr.plugins.vllm.models.kimi_k3.attn_res_all_reduce import api as all_reduce

CALLEE = "vllm.models.kimi_k3.amd.linear.attn_res"
(ATTN_RES,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)
FINAL = "vllm.models.kimi_k3.amd.latent_moe_runner.ROCmLatentMoERunner._maybe_reduce_final_output"
(FINAL_OUTPUT,) = (declared.route for declared in hook.routes() if declared.callee == FINAL)
RUN_SELF_ATTN = "vllm.models.kimi_k3.amd.linear.KimiDecoderLayer._run_self_attn"
(SELF_ATTN,) = (
    declared.route
    for declared in hook.routes()
    if declared.callee == RUN_SELF_ATTN and declared.route.__module__ == all_reduce.__name__
)

TOKENS, HIDDEN, ROWS = 4, 256, 4


@pytest.fixture
def op(monkeypatch):
    calls = []

    def fake(name):
        def call(*args, **kwargs):
            calls.append((args, kwargs))
            return name

        return call

    monkeypatch.setattr(api, "kimi_k3_attn_res", fake("aklr"))
    monkeypatch.setattr(api, "kimi_k3_attn_res_fp8", fake("aklr_fp8"))
    return calls


def operands():
    bf16 = dict(dtype=torch.bfloat16)
    return dict(
        prefix=torch.zeros(TOKENS, HIDDEN, **bf16),
        delta=torch.zeros(TOKENS, HIDDEN, **bf16),
        blocks=torch.zeros(TOKENS, ROWS, HIDDEN, **bf16),
        norm_weight=torch.ones(HIDDEN, **bf16),
        qk_weight=torch.ones(HIDDEN, **bf16),
        output_norm_weight=torch.ones(HIDDEN, **bf16),
    )


@pytest.mark.parametrize(
    ("changed", "write_idx"),
    [({"quant_dtype": torch.float8_e4m3fnuz}, 2), ({}, 1)],
    ids=["fnuz_fp8_output", "write_before_the_last_row"],
)
def test_what_no_contract_states_goes_back_to_vllm(op, changed, write_idx):
    x = operands()
    result = ATTN_RES(
        x["prefix"], x["delta"], x["blocks"], x["norm_weight"], x["qk_weight"], x["output_norm_weight"], 2,
        write_idx, 1e-6, 1e-5, **changed,
    )  # fmt: skip
    assert result is FallbackReason.OUT_OF_CONTRACT and op == []


@pytest.mark.parametrize(
    ("quant_dtype", "to"), [(None, "aklr"), (torch.float8_e4m3fn, "aklr_fp8")], ids=["bf16", "fp8"]
)
@pytest.mark.parametrize("write_idx", [-1, 2], ids=["no_write", "write_row_n"])
@pytest.mark.parametrize("with_optionals", [True, False], ids=["addend_and_norm", "neither"])
def test_a_supported_call_hands_every_operand_over(op, write_idx, with_optionals, quant_dtype, to):
    x = operands()
    delta = x["delta"] if with_optionals else None
    norm = x["output_norm_weight"] if with_optionals else None
    result = ATTN_RES(
        x["prefix"], delta, x["blocks"], x["norm_weight"], x["qk_weight"], norm, 2, write_idx, 1e-6, 1e-5,
        quant_dtype=quant_dtype,
    )  # fmt: skip
    assert result == to
    ((args, kwargs),) = op
    assert args[0] is x["prefix"] and args[1] is x["blocks"]
    assert args[2] is x["norm_weight"] and args[3] is x["qk_weight"]
    assert kwargs == dict(
        n_valid_rows=2,
        write_bank=write_idx >= 0,
        addend=delta,
        norm_weight=norm,
        score_eps=1e-6,
        norm_eps=1e-5,
    )


@pytest.fixture
def fused(monkeypatch):
    calls = []

    def fake(name):
        def call(partial, prefix, *args, **kwargs):
            calls.append((partial, prefix, args, kwargs))
            prefix.fill_(7)  # p
            return name

        return call

    monkeypatch.setattr(all_reduce, "kimi_k3_attn_res_all_reduce", fake("fused"))
    monkeypatch.setattr(all_reduce, "kimi_k3_attn_res_all_reduce_fp8", fake("fused_fp8"))
    return calls


def deferring(runner):
    """A deferred step that leaves ``runner``'s MoE all-reduce to the next residual."""
    return all_reduce.deferring(all_reduce.Plan({}, frozenset({id(runner)}), (), "", 0, 1, {id(runner): ()}))


def test_outside_a_deferred_step_vllm_reduces(fused):
    runner, states = object(), torch.zeros(TOKENS, HIDDEN, dtype=torch.bfloat16)
    assert FINAL_OUTPUT(runner, states, None, False) is FallbackReason.OUT_OF_CONTRACT
    # an attention without an o_proj the prefill entry takes: vLLM's
    assert (
        SELF_ATTN(SimpleNamespace(self_attn=SimpleNamespace()), None, None) is FallbackReason.OUT_OF_CONTRACT
    )
    with deferring(object()):
        # a runner the plan does not defer, and a reduced output
        assert FINAL_OUTPUT(runner, states, None, False) is FallbackReason.OUT_OF_CONTRACT
    with deferring(runner):
        assert FINAL_OUTPUT(runner, states, None, True) is FallbackReason.OUT_OF_CONTRACT
    assert fused == []


@pytest.mark.parametrize(
    ("quant_dtype", "to"), [(None, "fused"), (torch.float8_e4m3fn, "fused_fp8")], ids=["bf16", "fp8"]
)
@pytest.mark.parametrize("restarts", [False, True], ids=["pending_output", "restarted_prefix"])
def test_a_residual_reads_the_partial_the_step_left(op, fused, restarts, quant_dtype, to):
    runner, x = object(), operands()
    with deferring(runner):
        assert FINAL_OUTPUT(runner, x["delta"], None, False) is x["delta"]
        partial = x["delta"].view(TOKENS, HIDDEN)  # vLLM views the MoE's output
        prefix, delta = (partial, None) if restarts else (x["prefix"], partial)
        result = ATTN_RES(
            prefix, delta, x["blocks"], x["norm_weight"], x["qk_weight"], x["output_norm_weight"], 2, -1, 1e-6, 1e-5,
            quant_dtype=quant_dtype,
        )  # fmt: skip
    assert result == to and op == []
    ((got_partial, got_prefix, args, kwargs),) = fused
    assert got_partial is partial and (got_prefix is prefix) != restarts
    assert bool((prefix == 7).all())  # p in the prefix vLLM reads on
    assert args == (x["blocks"], x["norm_weight"], x["qk_weight"])
    assert kwargs == dict(
        n_valid_rows=2,
        write_bank=False,
        has_prefix=not restarts,
        norm_weight=x["output_norm_weight"],
        score_eps=1e-6,
        norm_eps=1e-5,
        tp_size=8,
    )


@pytest.mark.parametrize("read", ["never", "fnuz_fp8"])
def test_a_partial_no_launch_reads_stops_the_step(op, fused, read):
    runner, x = object(), operands()
    with pytest.raises(RuntimeError, match="read by no attention residual|no launch takes"):
        with deferring(runner):
            FINAL_OUTPUT(runner, x["delta"], None, False)
            if read == "fnuz_fp8":
                ATTN_RES(
                    x["prefix"], x["delta"], x["blocks"], x["norm_weight"], x["qk_weight"], x["output_norm_weight"],
                    2, -1, 1e-6, 1e-5, quant_dtype=torch.float8_e4m3fnuz,
                )  # fmt: skip
    assert fused == [] and op == []


def test_a_kind_of_residual_not_served_keeps_its_all_reduces():
    bf16 = (True, 4, False, False, False)
    fp8 = (True, 4, False, False, True)
    layer, kda_runner, mla_runner = object(), object(), object()
    plan = all_reduce.Plan(
        {id(layer): "o_proj"},
        frozenset({id(kda_runner), id(mla_runner)}),
        (),
        "",
        1,
        2,
        {id(layer): bf16, id(kda_runner): fp8, id(mla_runner): bf16},
    )
    served = plan.only([bf16])
    assert served.o_proj == {id(layer): "o_proj"} and served.moe == frozenset({id(mla_runner)})
    assert (served.layers, served.moes) == (1, 1)
    assert plan.only([fp8]).o_proj == {} and plan.only([fp8]).moe == frozenset({id(kda_runner)})
