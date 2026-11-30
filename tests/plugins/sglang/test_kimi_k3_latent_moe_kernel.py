# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's latent MoE kernels for SGLang's decode at 1-16 tokens (gfx950), whose 16-token schedule splits the front
GEMM four ways along K into float32 partials its postprocess sums: every workload of every committed file of those
schedules, with each scratch tensor the call allocates filled with all-ones bytes, and a front whose quarters of K
overflow where the whole K cancels, within the contract's bounds of the reference."""

import contextlib
import json
from pathlib import Path

import pytest
import torch

from aklr.core.contract.registry import ContractRegistry
from tests.op_case import OpCase

_OP = Path(__file__).resolve().parents[3] / "aklr/plugins/sglang/models/kimi_k3/impls/triton"
_NAME = "kimi_k3_latent_moe_gate_up_interleaved_model_dim7168_latent_dim3584_n_routed896_inter_dim384_shared_inter_dim768"
# the decode schedules' files: every workload at 16 tokens or fewer
_DECODE_MAX_TOKENS = 16


def _schemas():
    """The committed files of the 1-16 token schedules, by their workloads."""
    return [
        p
        for p in sorted((_OP / _NAME).glob("*.json"))
        if max(w["axes"]["n_tokens"] for w in json.loads(p.read_text())["workloads"]) <= _DECODE_MAX_TOKENS
    ]


def _cases():
    return [
        pytest.param(p, w["axes"]["n_tokens"], id=f"{p.stem}-{w['axes']['n_tokens']}")
        for p in _schemas()
        for w in json.loads(p.read_text())["workloads"]
    ]


@contextlib.contextmanager
def _poisoned_scratch():
    """torch.empty, while in effect, filling each CUDA tensor it makes with all-ones bytes (NaN as float32); the
    tensors it filled, so that a test can tell the call's scratch went through it."""
    filled = []
    empty = torch.empty

    def poisoned(*args, **kwargs):
        t = empty(*args, **kwargs)
        if t.is_cuda and t.numel():
            t.reshape(-1).view(torch.uint8).fill_(255)
            filled.append(t)
        return t

    torch.empty = poisoned
    try:
        yield filled
    finally:
        torch.empty = empty


def _run(builder_registry, path, n_tokens, args_of):
    """The file's kernel at n_tokens on its inputs args_of(case) (its outputs NaN until written), the call's scratch
    poisoned: (the outputs, the case, the inputs, how many scratch tensors the call allocated)."""
    data = json.loads(path.read_text())
    contract = ContractRegistry.default().for_schema_json(data)
    (axes,) = [w["axes"] for w in data["workloads"] if w["axes"]["n_tokens"] == n_tokens]
    case = OpCase(contract.point_from_json(data, axes))
    schema = contract.narrow(
        case.point, workloads=[contract.workload_for(case.point, {})], kernel=data["kernel"]
    )
    runnable = builder_registry.build(schema)
    args = args_of(case)
    call = dict(case.call({n: t.cuda() if torch.is_tensor(t) else t for n, t in args.items()}, "cuda"))
    for name in contract.outputs:
        shape = contract.dtype_storage_shape_of(name, case.point)
        call[name] = torch.full(
            shape, float("nan"), dtype=getattr(torch, case.point.dtypes[name]), device="cuda"
        )
    with _poisoned_scratch() as filled:
        runnable(**call)
        torch.cuda.synchronize()
    return {n: call[n] for n in contract.outputs}, case, args, len(filled)


@pytest.mark.gfx950
@pytest.mark.parametrize(("path", "n_tokens"), _cases())
@pytest.mark.parametrize("input_set", ["numeric/0", "numeric/1"])
def test_the_kernel_matches_the_reference_on_poisoned_scratch(builder_registry, path, n_tokens, input_set):
    """The split front's partials and the rest of the call's scratch start as all-ones bytes (NaN as float32): a
    scratch word read before it is written would carry a NaN into the outputs."""
    outputs, case, args, filled = _run(builder_registry, path, n_tokens, lambda case: case.inputs(input_set))
    assert filled, "the call allocated no scratch through torch.empty: the poisoning tested nothing"
    assert case.compare(outputs, args) == {}


# A shared gate column whose eight products of 2^126, one at the start of eight 256-wide K blocks, cancel: two
# negative in the front's first quarter of K, four positive in the second, two negative in the third. Summed in
# order the column peaks at 2^127 and ends at 0; the second quarter's partial alone is 2^128, past float32.
_BIG = 2.0**63
_NEGATIVE = (0, 1, 14, 15)
_POSITIVE = (7, 8, 9, 10)


def _cancelling(case):
    args = case.inputs("numeric/0")
    x, w = args["hidden_states"].clone(), args["front_weight"].clone()
    k = [256 * b for b in _NEGATIVE + _POSITIVE]
    x[0, k] = _BIG
    w[:, k] = 0
    w[0] = 0
    w[0, [256 * b for b in _POSITIVE]] = _BIG
    w[0, [256 * b for b in _NEGATIVE]] = -_BIG
    return {**args, "hidden_states": x, "front_weight": w}


@pytest.mark.gfx950
@pytest.mark.parametrize(
    "path",
    [
        pytest.param(p, id=p.stem)
        for p in _schemas()
        if any(w["axes"]["n_tokens"] == 16 for w in json.loads(p.read_text())["workloads"])
    ],
)
def test_a_split_partial_that_overflows_is_summed_over_the_whole_k(builder_registry, path):
    """At 16 tokens the front's quarters of K are float32 partials; where finite inputs overflow one that the whole
    K cancels, the kernel's front is still the whole K's: the shared gate 0, not infinite."""
    outputs, case, args, _ = _run(builder_registry, path, 16, _cancelling)
    assert all(torch.isfinite(t.float()).all() for t in outputs.values())
    assert case.compare(outputs, args) == {}
