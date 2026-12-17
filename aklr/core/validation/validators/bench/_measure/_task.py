###############################################################################
# SPDX-License-Identifier: MIT
#
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################


from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from pydantic import TypeAdapter

from aklr.core.contract.op import OpContract as Schema
from aklr.core.validation._execution import RunnerCrashed, TaskTimeout
from aklr.core.validation.validators.bench._measure._built_kernel import BuiltKernel
from aklr.core.validation.validators.bench._measure._contract_workload import ContractWorkload
from aklr.core.validation.validators.bench._measure._op_bench import OpBench
from aklr.core.validation.validators.bench._measure._profile import MeasurementProfile
from aklr.core.validation.validators.bench._measure._result import WorkloadResult
from aklr.core.validation.validators.report._finding import FindingCode, FindingRaised, Outcome
from aklr.core.validation.validators.report._markdown import schema_short_name

if TYPE_CHECKING:
    from aklr.core.validation._execution import ExecutionContext, ExecutionFuture
    from aklr.core.validation.validators.bench._measure._input_sampler import InputSampler
    from aklr.core.validation.validators.bench._plan._plan import WorkloadPlan

__all__ = ["BenchTask"]


@dataclass(frozen=True)
class BenchTask:
    schema_path: str
    schema: Schema
    workloads: tuple[WorkloadPlan, ...]
    profile: MeasurementProfile
    bench_type: type[OpBench]

    @property
    def ranks(self) -> int:
        return self.bench_type.ranks(self.schema)

    @property
    def cost(self) -> float:
        return sum(
            1 + ContractWorkload.of(self.schema, w.key.axes).input_bytes / 2**30 for w in self.workloads
        )

    def failed(self, code: FindingCode, detail: str) -> list[WorkloadResult]:
        return [WorkloadResult.failed(self.schema_path, w.key, code, detail) for w in self.workloads]

    def results(self, future: ExecutionFuture) -> list[WorkloadResult]:
        try:
            return TypeAdapter(list[WorkloadResult]).validate_json(future.result())
        except TaskTimeout as error:
            return self.failed(FindingCode.TASK_TIMEOUT, str(error))
        except RunnerCrashed as error:
            return self.failed(FindingCode.TASK_CRASHED, str(error))
        except ValueError as error:
            return self.failed(FindingCode.PLATFORM_FAULT, f"unparsable task result: {error}")
        except Exception as error:  # noqa: BLE001 -- the task's own code raised: aklr's fault
            return self.failed(FindingCode.PLATFORM_FAULT, f"the task failed: {error}")

    def summary(self, results: list[WorkloadResult]) -> str:
        outcomes = [{FindingCode(f.code).outcome for f in r.findings} for r in results]
        failed = sum(Outcome.ACCURACY_FAILED in o for o in outcomes)
        unmeasured = sum(Outcome.NOT_MEASURED in o for o in outcomes)
        compared = (r.comparison(self.profile) for r in results)
        speedups = [c.speedup for c in compared if c is not None]
        timed = f"speedup {min(speedups):.3f}-{max(speedups):.3f}" if speedups else "none timed"
        line = f"{schema_short_name(self.schema_path)}: {len(results)} workloads, {timed},"
        line += f" accuracy {len(results) - failed - unmeasured}/{len(results)} passed"
        return line + (f", {unmeasured} not measured" if unmeasured else "")

    @staticmethod
    def draw_meta(sampler: InputSampler, trial: int) -> dict[str, Any]:
        import torch

        from aklr.core.contract import semantics
        from aklr.core.validation import traces
        from aklr.core.validation.validators.workload_key import WorkloadKey

        sizes = sampler.sizes_of(trial)
        work = ContractWorkload.of(sampler.schema, sampler.axes, sizes)
        scalars = work.workload_json.get("scalars", {})
        inputs = {}
        with torch.device("meta"):
            for name in work.schema.inputs:
                if name in scalars:
                    inputs[name] = scalars[name]
                elif name in work.distributions:
                    shape = work.contract.dtype_storage_shape_of(name, work.point)
                    dtype = semantics.torch_dtypes(work.point.dtypes[name])[0]
                    inputs[name] = torch.empty(shape, dtype=dtype)
            if sampler.calls:
                adapter = traces.adapter(work.schema, work.contract)
                seed = WorkloadKey.seed(work.schema.name, sizes, f"trial {trial}")
                traced = adapter.tensors(sampler.calls[trial], torch.Generator().manual_seed(seed))
                if not all(t.is_meta for t in traced.values()):
                    raise RuntimeError("trace adapter needs real inputs")
                inputs.update(traced)
        return inputs

    @staticmethod
    def replay_inputs(inputs: dict[str, Any], device: Any) -> dict[str, Any]:
        import torch

        return {
            name: torch.empty_like(value, device=device) if torch.is_tensor(value) else value
            for name, value in inputs.items()
        }

    def calls(self, *, role: str) -> Iterator[tuple[str, Callable[[], object]]]:
        import torch

        from aklr.core.runtime.dispatch import KernelDispatcher

        device = torch.device("cuda", 0)
        with torch.no_grad():
            if role == "baseline":
                self.bench_type.setup(self.schema)
            if role == "candidate":
                candidate = BuiltKernel.build(self.schema, device)
            else:
                candidate = BuiltKernel(self.schema, KernelDispatcher(self.schema), device)
            bench = self.bench_type(self.schema_path, candidate, self.profile, device)
            for workload in self.workloads:
                sampler = bench.sampler(workload)
                for trial in range(sampler.num_trials(1)):
                    yield str(workload.key), partial(self._call, bench, sampler, workload, trial, role)

    def _call(
        self, bench: OpBench, sampler: InputSampler, workload: WorkloadPlan, trial: int, role: str
    ) -> None:
        sizes = sampler.sizes_of(trial)
        inputs = self.replay_inputs(self.draw_meta(sampler, trial), bench.device)
        if role == "candidate":
            call = bench.candidate.bind(inputs, workload.key.axes, sizes)
        else:
            call = workload.opponent.bind(bench, inputs, workload.key, sizes)
        if call is not None:
            call()

    def run(self, context: ExecutionContext) -> str:
        import torch
        import torch.distributed as dist

        from aklr.core.validation.validators.validator import Progress

        if dist.get_world_size() != self.ranks:
            raise RuntimeError(
                f"{self.schema_path} runs on {self.ranks} ranks, its task on {dist.get_world_size()}"
            )
        count = len(self.workloads)
        device = torch.device("cuda", torch.cuda.current_device())
        Progress("bench").write(f"running {self.schema_path} ({count} workloads) on {device}")
        with torch.no_grad():
            try:
                with FindingCode.PLATFORM_FAULT.failing_every_rank("the op's setup"):
                    self.bench_type.setup(self.schema)
            except FindingRaised as failure:
                results = self.failed(failure.code, failure.detail)
                return TypeAdapter(list[WorkloadResult]).dump_json(results).decode()
            try:
                with FindingCode.BUILD_FAILED.failing_every_rank("building the Candidate"):
                    candidate = BuiltKernel.build(self.schema, device)
            except FindingRaised as failure:
                results = self.failed(failure.code, failure.detail)
            else:
                bench = self.bench_type(self.schema_path, candidate, self.profile, device)
                results = []
                for plan in self.workloads:
                    try:
                        results.append(bench.measure(plan))
                    except FindingRaised as failure:
                        results.append(
                            WorkloadResult.failed(self.schema_path, plan.key, failure.code, failure.detail)
                        )
                del bench, candidate
            self.bench_type.teardown(self.schema)
        return TypeAdapter(list[WorkloadResult]).dump_json(results).decode()
