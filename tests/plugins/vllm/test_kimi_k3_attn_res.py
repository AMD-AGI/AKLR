# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's attention residual on vLLM to AKLR's kimi_k3_attn_res and kimi_k3_attn_res_fp8: what the route takes
and how it hands it over."""

from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.kimi_k3.attn_res import api

CALLEE = "vllm.models.kimi_k3.amd.linear.attn_res"
(ATTN_RES,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)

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


PREFILL = 6721  # rows of a prefill step: 4096 + 2048 + 512 + 65 in the route's chunks


def prefill_operands(rows, bank_rows):
    bf16 = dict(dtype=torch.bfloat16)
    return dict(
        prefix=torch.zeros(rows, HIDDEN, **bf16),
        delta=torch.ones(rows, HIDDEN, **bf16),
        blocks=torch.zeros(rows, bank_rows, HIDDEN, **bf16),
        norm_weight=torch.ones(HIDDEN, **bf16),
        qk_weight=torch.ones(HIDDEN, **bf16),
        output_norm_weight=torch.ones(HIDDEN, **bf16),
    )


@pytest.fixture
def kernels(monkeypatch):
    """AKLR's two ops, serving the row counts in ``counts`` (1 in every output row, the addend folded into the
    prefix) and declining the rest for the rows; vLLM's kernel (2 in every output row, the addend folded in). Each
    records the row counts it is called with."""
    state = SimpleNamespace(counts=set(), reason=FallbackReason.NO_WORKLOAD, aklr=[], vllm=[])

    def op(
        prefix,
        bank,
        score_norm_weight,
        score_proj_weight,
        *,
        addend,
        out=None,
        quantized=None,
        scale=None,
        **_,
    ):
        state.aklr.append(len(prefix))
        if len(prefix) not in state.counts:
            return state.reason
        prefix += addend
        if out is not None:
            return out.fill_(1)
        return quantized.fill_(1), scale.fill_(1)

    def vllm(prefix, delta, blocks, *args, quant_dtype=None):
        state.vllm.append(len(prefix))
        prefix += delta
        if quant_dtype is None:
            return torch.full_like(prefix, 2)
        return torch.full(prefix.shape, 2, dtype=quant_dtype), torch.full((len(prefix), 1), 2.0)

    monkeypatch.setattr(api, "kimi_k3_attn_res", op)
    monkeypatch.setattr(api, "kimi_k3_attn_res_fp8", op)
    monkeypatch.setattr(api, "original", lambda route: vllm)
    return state


def call_prefill(x, num_blocks, quant_dtype=None):
    return ATTN_RES(
        x["prefix"], x["delta"], x["blocks"], x["norm_weight"], x["qk_weight"], x["output_norm_weight"], num_blocks,
        -1, 1e-6, 1e-5, quant_dtype=quant_dtype,
    )  # fmt: skip


@pytest.mark.parametrize(
    ("quant_dtype", "num_blocks"), [(None, 3), (torch.float8_e4m3fn, 4)], ids=["bf16", "fp8"]
)
def test_a_prefill_count_without_a_kernel_goes_in_chunks_into_one_output(kernels, quant_dtype, num_blocks):
    kernels.counts = {4096, 512}  # 2048 and the 65 left have no kernel
    x = prefill_operands(PREFILL, 8)
    result = call_prefill(x, num_blocks, quant_dtype)
    out = (result if quant_dtype is None else result[0]).float()
    assert kernels.aklr == [PREFILL, 4096, 2048, 512, 65] and kernels.vllm == [2048, 65]
    assert (out[:4096] == 1).all() and (out[4096:6144] == 2).all()
    assert (out[6144:6656] == 1).all() and (out[6656:] == 2).all()
    if quant_dtype is not None:
        scale = result[1]
        assert scale.shape == (PREFILL, 1) and (scale[:4096] == 1).all() and (scale[6656:] == 2).all()
    # every row's addend folded into the prefix once
    assert (x["prefix"] == 1).all()
    # the counts declined for the rows are not asked again
    kernels.aklr.clear(), kernels.vllm.clear()
    call_prefill(prefill_operands(PREFILL, 8), num_blocks, quant_dtype)
    assert kernels.aklr == [PREFILL, 4096, 512] and kernels.vllm == [2048, 65]


@pytest.mark.parametrize(
    ("rows", "reason", "asked"),
    [
        (PREFILL, FallbackReason.NO_WORKLOAD, [PREFILL, 4096, 2048, 512, 65]),
        (256, FallbackReason.NO_WORKLOAD, [256]),
        (PREFILL, FallbackReason.DISABLED, [PREFILL]),
    ],
    ids=["no_chunk_has_a_kernel", "at_most_the_smallest_chunk", "declined_not_for_the_rows"],
)
def test_a_call_no_chunk_serves_is_vllms_whole(kernels, rows, reason, asked):
    kernels.reason = reason
    x = prefill_operands(rows, 6)
    assert call_prefill(x, 5) is reason
    assert kernels.aklr == asked and kernels.vllm == []
    # nothing ran: the prefix is untouched for vLLM's own call
    assert (x["prefix"] == 0).all()


def test_a_captured_call_does_not_go_in_chunks(kernels, monkeypatch):
    kernels.counts = {256}
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    x = prefill_operands(480, 6)
    assert call_prefill(x, 5) is FallbackReason.NO_WORKLOAD
    assert kernels.aklr == [480] and kernels.vllm == []
    assert (x["prefix"] == 0).all()
