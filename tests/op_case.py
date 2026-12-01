# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from aklr.core.contract import semantics
from aklr.core.contract.fastkey import CallArgs
from aklr.core.contract.op import OpContract
from aklr.core.contract.registry import ContractRegistry
from aklr.core.contract.spec import SOURCE_SUFFIXES, Language, PointSpec
from tests.plugins.aiter.provider import cases as ops_cases
from tests.plugins.sglang import cases as sglang_cases
from tests.plugins.vllm import cases as vllm_cases

# the gemm@1.0 kernel the CPU tests serve: out = a @ b.T
GEMM_KERNEL_SOURCE = "def run(*, a, b, out, **_):\n    out.copy_(a @ b.mT)\n"
# the same in hip, bf16 only
HIP_GEMM_KERNEL_SOURCE = """\
// out = a @ b.T in bf16, a thread an output element.
#include <ATen/hip/HIPContext.h>
#include <hip/hip_bf16.h>
#include <optional>
#include <torch/library.h>

namespace {

__global__ void gemm(const __hip_bfloat16 *a, const __hip_bfloat16 *b, __hip_bfloat16 *out,
                     int k) {
    float acc = 0.0f;
    for (int i = 0; i < k; ++i) {
        acc += __bfloat162float(a[blockIdx.x * k + i]) * __bfloat162float(b[threadIdx.x * k + i]);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = __float2bfloat16(acc);
}

void run(const at::Tensor &a, const at::Tensor &b, bool trans_b,
         const std::optional<at::Tensor> &bias, at::ScalarType out_dtype, at::Tensor &out) {
    gemm<<<a.size(0), b.size(0), 0, at::hip::getCurrentHIPStream()>>>(
        static_cast<const __hip_bfloat16 *>(a.data_ptr()),
        static_cast<const __hip_bfloat16 *>(b.data_ptr()),
        static_cast<__hip_bfloat16 *>(out.data_ptr()), static_cast<int>(a.size(1)));
}

} // namespace

#define TORCH_LIBRARY_EXPAND(ns, m) TORCH_LIBRARY(ns, m)
TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {
    m.def("run(Tensor a, Tensor b, bool trans_b, Tensor? bias, ScalarType out_dtype, "
          "Tensor(a!) out) -> ()",
          &run);
}
"""
# the same in hsaco: launches its code object, so no test without a GPU calls it
HSACO_GEMM_KERNEL_SOURCE = '''\
"""out = a @ b.T in bf16 from a code object, a thread an output element."""

import struct

from aklr.core.jit import hsaco

from .codeobjects import GEMM

_GEMM = hsaco.Kernel(GEMM, "gemm")


def run(*, a, b, trans_b, bias, out_dtype, out):
    kernarg = struct.pack("<QQQii", a.data_ptr(), b.data_ptr(), out.data_ptr(), b.shape[0], a.shape[1])
    _GEMM.launch((a.shape[0],), (b.shape[0],), kernarg, device=a.device)
'''
KERNEL_TARGET = {"arch": "gfx950", "hardware": "MI355X"}  # as the committed schemas


_NO_OP_KERNEL_SOURCE = "def run(**call): ...\n"  # a schema's kernel no test runs

# every contract's small Points (tests/plugins/aiter/provider/cases.py, tests/plugins/<framework>/cases.py),
# contract order: each contract's base Point first
_SMALL_POINTS: tuple[PointSpec, ...] = tuple(
    sorted(
        (
            *ops_cases.SMALL_POINTS,
            *sglang_cases.SMALL_POINTS,
            *vllm_cases.SMALL_POINTS,
        ),
        key=lambda point: point.contract_id,
    )
)


class OpCase:
    """One registered contract at its small Point."""

    contract: OpContract
    point: PointSpec

    def __init__(self, point: PointSpec) -> None:
        contract = ContractRegistry.default().get(point.contract_id)
        contract.check_point(point)
        if not contract.domain.contains(point):
            raise ValueError(f"{point.contract_id}: the Point is outside the domain")
        self.contract, self.point = contract, point

    @classmethod
    def all(cls) -> tuple[OpCase, ...]:
        """Every small Point's case, in contract order."""
        return tuple(cls(point) for point in _SMALL_POINTS)

    @classmethod
    def of(cls, contract_id: str) -> OpCase:
        """The first case of ``contract_id``; ``KeyError`` for a contract without one."""
        case = next((c for c in cls.all() if c.contract_id == contract_id), None)
        if case is None:
            raise KeyError(contract_id)
        return case

    @property
    def contract_id(self) -> str:
        """The contract id: the case's pytest id."""
        return self.contract.contract_id

    def schema(
        self,
        kernel_source: str = _NO_OP_KERNEL_SOURCE,
        *,
        language: Language = "flydsl",
        other_sources: Mapping[str, str] | None = None,
    ) -> OpContract:
        """The schema serving the Point: the contract narrowed to one workload, its kernel
        ``kernel_source`` in kernel.py (kernel.hip in hip) beside ``other_sources``."""
        entry_file = f"kernel{SOURCE_SUFFIXES[language][0]}"
        sources = {entry_file: kernel_source, **(other_sources or {})}
        return self.contract.narrow(
            self.point,
            workloads=[self.contract.workload_for(self.point, {})],
            kernel={
                "language": language,
                "targets": [KERNEL_TARGET],
                "entry_point": f"{entry_file}::run",
                "sources": [{"path": p, "content": c} for p, c in sorted(sources.items())],
            },
        )

    def inputs(self, input_set: str = "numeric/0", *, rank: int = 0) -> dict[str, Any]:
        """The row-major inputs of ``input_set`` that ``rank`` draws on the CPU (``row_major_inputs``)."""
        schema = self.schema()
        schema_json = schema.model_dump(mode="json")
        return semantics.row_major_inputs(
            schema_json,
            schema_json["workloads"][0],
            schema.distributions_at(self.point),
            input_set=input_set,
            device="cpu",
            rank=rank,
        )

    def call(self, row_major_args: Mapping[str, Any], device: str = "cpu") -> CallArgs:
        """The api call of ``row_major_args`` stored on ``device``: every api param, the Point's layout
        facts, attrs and output dtypes at their params, the required outputs allocated."""
        contract, point = self.contract, self.point
        schema_json = self.schema().model_dump(mode="json")
        call = {p.name: p.default for p in contract.api_params}
        call.update(semantics.stored_inputs(schema_json, row_major_args, device=device))
        for fact in contract.layout_variants.by_name[point.layout_variant_name].detect_facts:
            param_name = fact.location.param_name(fact.name)
            if param_name is not None:
                call[param_name] = fact.expected_value
        for name, attr in contract.attrs.items():
            if attr.param_name is not None:
                call[attr.param_name] = point.attrs[name]
        for o, spec in contract.outputs.items():
            if spec.dtype.param_name is not None:
                call[spec.dtype.param_name] = semantics.torch_dtypes(point.dtypes[o])[0]
        for o in contract.required_outputs:
            dtype = semantics.torch_dtypes(point.dtypes[o])[0]
            call[o] = torch.empty(contract.storage_shape_of(o, point), dtype=dtype, device=device)
        return call
