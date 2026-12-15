###############################################################################
# SPDX-License-Identifier: MIT
#
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################


from __future__ import annotations

import contextlib
import functools
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath

from aklr.core.contract.op import OpContract as Schema
from aklr.core.contract.registry import ContractRegistry
from aklr.core.contract.spec import WorkloadSpec as Workload
from aklr.core.platform.device import DeviceTarget
from aklr.core.platform.toolchain import unmet_requirement
from aklr.core.validation.validators.bench._plan._opponent import IncumbentOpponent
from aklr.core.validation.validators.bench._plan._threshold import Threshold
from aklr.core.validation.validators.report._finding import FindingCode, FindingRaised
from aklr.core.validation.validators.validation_scope import ValidationScope
from aklr.core.validation.validators.workload_key import WorkloadKey

__all__ = ["BaseSchema", "IncumbentPool", "SchemaReads"]


@dataclass(frozen=True)
class BaseSchema:
    schema: Schema
    workloads_at: dict[str, tuple[Workload, ...]]


class SchemaReads:
    def __init__(self, scope: ValidationScope) -> None:
        self.scope = scope
        self.paths_at_base = functools.cache(scope.paths_at_base)
        self._texts: dict[str, str] = {}
        self._base_schemas: dict[tuple[str, str], BaseSchema | None] = {}
        self._kept_kernels: dict[tuple[str, str], frozenset[str]] = {}

    def read_texts(self, base_paths: Sequence[str]) -> None:
        with contextlib.suppress(ValueError):
            self._texts.update(self.scope.texts_at_base([p for p in base_paths if p not in self._texts]))

    def base_schema(self, base_path: str, contract_id: str) -> BaseSchema | None:
        key = (base_path, contract_id)
        if key not in self._base_schemas:
            if base_path not in self._texts:
                self._texts[base_path] = self.scope.text_at_base(base_path)
            text = self._texts[base_path]
            try:
                json.loads(text)
            except ValueError as error:
                detail = f"the base file {base_path} is not JSON: {error}"
                raise FindingRaised(FindingCode.PLATFORM_FAULT, detail) from error
            registry = ContractRegistry.default()
            contract = registry.get(contract_id)
            workloads_at: dict[str, list[Workload]] = {}
            try:
                base = registry.parse_schema(text.encode(), base_path)
                for workload in base.workloads:
                    point = base.point_with_contract_id(workload.axes, contract_id)
                    contract.check_point(point)
                    workloads_at.setdefault(point.key(), []).append(workload)
            except ValueError:
                self._base_schemas[key] = None
            else:
                self._base_schemas[key] = BaseSchema(base, {k: tuple(w) for k, w in workloads_at.items()})
        return self._base_schemas[key]

    def kept_kernels(self, directory: str, name: str) -> frozenset[str]:
        key = (directory, name)
        if key not in self._kept_kernels:
            registry = ContractRegistry.default()
            kept = set()
            for kept_file in sorted((self.scope.root / directory).glob(f"*/{name}/*.json")):
                kept_path = self.scope.relative_path(kept_file)
                if ValidationScope.path_kind(kept_path) != "schema_data":
                    continue
                try:
                    kept.add(registry.parse_schema(kept_file.read_bytes(), kept_path).kernel.content_hash)
                except ValueError:
                    continue
            self._kept_kernels[key] = frozenset(kept)
        return self._kept_kernels[key]


@dataclass(frozen=True)
class IncumbentPool:
    schema: Schema
    schemas: dict[str, BaseSchema]
    target: DeviceTarget
    min_speedup: float
    baseline: str
    kept_kernels: frozenset[str]
    has_base: bool = True

    @classmethod
    def read(
        cls,
        reads: SchemaReads,
        path: str,
        schema: Schema,
        target: DeviceTarget,
        min_speedup: float,
        baseline: str,
    ) -> IncumbentPool:
        scope = reads.scope
        directory = str(PurePosixPath(path).parents[2])
        schemas = {}
        if scope.base_sha is not None:
            matched = [
                p
                for p in reads.paths_at_base(directory)
                if ValidationScope.path_kind(p) == "schema_data"
                and PurePosixPath(p).parent.name == schema.name
            ]
            reads.read_texts(matched)
            for base_path in matched:
                base = reads.base_schema(base_path, schema.contract_id)
                if base is not None:
                    schemas[base_path] = base
        kept = reads.kept_kernels(directory, schema.name) if schemas else frozenset()
        return cls(schema, schemas, target, min_speedup, baseline, kept, scope.base_sha is not None)

    def _served(self, base: BaseSchema, workload: Workload) -> Workload | None:
        if not base.schema.kernel.sources:
            return None
        point_key = self.schema.point_with_contract_id(workload.axes, self.schema.contract_id).key()
        key = WorkloadKey.from_workload(workload)
        return min(
            base.workloads_at.get(point_key, ()),
            key=lambda w: WorkloadKey.from_workload(w) != key,
            default=None,
        )

    def _runs_here(self, base: Schema) -> bool:
        return (
            DeviceTarget.matches_target(self.target, base.kernel.targets)
            and unmet_requirement(base.kernel.requires) is None
        )

    def defends(self, workload: Workload) -> bool:
        return any(
            base.schema.kernel.same_kernel(self.schema.kernel) and self._runs_here(base.schema)
            for base in self.schemas.values()
            if self._served(base, workload) is not None
        )

    @staticmethod
    def _is_same_call(served: Workload, workload: Workload) -> bool:
        is_same_key = WorkloadKey.from_workload(served) == WorkloadKey.from_workload(workload)
        return is_same_key and served.scalars == workload.scalars

    def holds(self, workload: Workload) -> bool:
        if not self.has_base:
            return workload.qualifies(Threshold.SOFT_ENTRY.bar)
        for base in self.schemas.values():
            served = self._served(base, workload)
            if served is None or not self._is_same_call(served, workload):
                continue
            if base.schema.kernel.same_kernel(self.schema.kernel) and self._runs_here(base.schema):
                return True
        return False

    def incumbent(self, workload: Workload) -> IncumbentOpponent | None:
        if not self.schemas:
            return None
        own = self.schema.kernel.content_hash
        ranked = []
        for path, base in self.schemas.items():
            served = self._served(base, workload)
            if served is None or base.schema.kernel.content_hash == own:
                continue
            if base.schema.kernel.content_hash not in self.kept_kernels:
                continue
            if not (self._runs_here(base.schema) and served.qualifies(self.min_speedup)):
                continue
            speedup = served.speedup if self._is_same_call(served, workload) else None
            rank = (speedup or 0.0, base.schema.kernel.content_hash, path)
            ranked.append((rank, IncumbentOpponent(self.baseline, path, base.schema, speedup)))
        return max(ranked, key=lambda item: item[0], default=(None, None))[1]
