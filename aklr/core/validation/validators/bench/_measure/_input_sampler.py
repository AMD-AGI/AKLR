###############################################################################
# SPDX-License-Identifier: MIT
#
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################


from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from aklr.core.contract.op import OpContract
from aklr.core.validation import traces
from aklr.core.validation.validators.bench._measure._contract_workload import ContractWorkload
from aklr.core.validation.validators.workload_key import WorkloadKey

__all__ = ["InputSampler"]


@dataclass(frozen=True)
class InputSampler:
    schema: OpContract
    axes: dict[str, int]
    calls: tuple[dict[str, Any], ...] = ()

    def num_trials(self, default: int) -> int:
        return len(self.calls) or default

    def sizes_of(self, trial: int) -> dict[str, int]:
        return self.axes | self.calls[trial]["axes"] if self.calls else self.axes

    def draw_meta(self, trial: int) -> dict[str, Any]:
        import torch

        from aklr.core.contract import semantics

        sizes = self.sizes_of(trial)
        workload = ContractWorkload.of(self.schema, self.axes, sizes)
        contract, point = workload.contract, workload.point
        scalars = workload.workload_json.get("scalars", {})
        inputs: dict[str, Any] = {}
        for name in workload.schema.inputs:
            if name in scalars:
                inputs[name] = scalars[name]
            elif name in workload.distributions:
                dtype = semantics.torch_dtypes(point.dtypes[name])[0]
                inputs[name] = torch.empty(
                    contract.dtype_storage_shape_of(name, point), dtype=dtype, device="meta"
                )
        if self.calls:
            from torch._subclasses.fake_tensor import FakeTensorMode

            generator = torch.Generator().manual_seed(
                WorkloadKey.seed(self.schema.name, sizes, f"trial {trial}")
            )
            with FakeTensorMode():
                traced = traces.adapter(workload.schema, contract).tensors(self.calls[trial], generator)
            inputs |= {
                name: torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device="meta")
                for name, t in traced.items()
            }
        return inputs

    def draw(self, trial: int, rank: int, device: Any) -> dict[str, Any]:
        return self.draw_group(trial, rank + 1, device)[rank]

    def draw_group(self, trial: int, ranks: int, device: Any) -> list[dict[str, Any]]:
        sizes = self.sizes_of(trial)
        workload = ContractWorkload.of(self.schema, self.axes, sizes)
        input_sets = [workload.draw(f"trial {trial}", device, rank) for rank in range(ranks)]
        if self.calls:
            import torch

            generator = torch.Generator().manual_seed(
                WorkloadKey.seed(self.schema.name, sizes, f"trial {trial}")
            )
            op = traces.adapter(self.schema, workload.contract)
            traced = op.tensors(self.calls[trial], generator)
            for inputs in input_sets:
                inputs.update({name: t.to(device) for name, t in traced.items()})
        return input_sets
