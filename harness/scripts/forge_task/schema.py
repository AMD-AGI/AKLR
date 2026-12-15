# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Read the fields a task needs out of one kernel-less AKLR schema: what it computes and the workloads it is scored on."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path


class SchemaError(ValueError):
    """The AKLR checkout does not hold the requested schema, or holds it ambiguously."""


@dataclass(frozen=True)
class Workload:
    """One scored point of a schema: its variable axes."""

    axes: dict[str, int]

    @property
    def case_id(self) -> str:
        """The workload's name in the driver's output: its axes in schema order, one token."""
        return ",".join(f"{name}={value}" for name, value in self.axes.items())


@dataclass(frozen=True)
class Schema:
    """An AKLR schema as a task sees it."""

    path: Path
    op_dir: str
    name: str
    description: str
    op_type: str
    axes: dict[str, dict]
    attrs: dict[str, object]
    inputs: dict[str, dict]
    outputs: dict[str, dict]
    compare: dict[str, object]
    workloads: tuple[Workload, ...]
    # the op folder under aklr/plugins/ (vllm/layers/<op>, aiter/provider/<op>): where a delivered kernel goes
    op_package: str = ""
    # the contract the schema is of: a family's schemas share it
    contract_id: str = ""

    @property
    def constant_axes(self) -> dict[str, int]:
        return {name: spec["value"] for name, spec in self.axes.items() if spec.get("type") == "const"}

    @property
    def variable_axes(self) -> tuple[str, ...]:
        return tuple(name for name, spec in self.axes.items() if spec.get("type") == "var")


def find(aklr_root: Path, name: str) -> Path:
    """The kernel-less schema file named ``name`` in an AKLR checkout."""
    pattern = f"aklr/plugins/aiter/provider/*/impls/*/{name}/*.json"
    matches = [
        path
        for path in sorted(aklr_root.glob(pattern))
        if not json.loads(path.read_text())["kernel"]["sources"]
    ]
    if not matches:
        raise SchemaError(f"no kernel-less schema {name!r} under {aklr_root} ({pattern})")
    if len(matches) > 1:
        raise SchemaError(
            f"{len(matches)} kernel-less schemas named {name!r} under {aklr_root}; expected one"
        )
    return matches[0]


def _op_package(op_folder: Path) -> str:
    """The op folder's path under aklr/plugins/ (a regime laid out as the tree under a shared directory holds it too);
    an AITER provider's op where no plugins/ is in the path."""
    parts = op_folder.parts
    plugins = [i for i, part in enumerate(parts) if part == "plugins"]
    return "/".join(parts[plugins[-1] + 1 :]) if plugins else f"aiter/provider/{op_folder.name}"


def load(path: Path) -> Schema:
    """Load a schema file kept where AKLR keeps them, aklr/plugins/<plugin's op folder>/impls/<language>/<name>/<uuid>.json
    (aiter/provider/<op>, vllm/layers/<op>, ...): the op folder is where a delivered kernel goes."""
    path = path.resolve()
    if len(path.parents) < 4 or path.parents[2].name != "impls":
        raise SchemaError(f"{path}: not under aklr/plugins/aiter/provider/<op>/impls/<language>/<name>/")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        schema = Schema(
            path=path,
            op_dir=path.parents[3].name,
            name=str(data["name"]),
            contract_id=str(data.get("contract_id", "")),
            description=str(data.get("description") or "").strip(),
            op_type=str(data["op_type"]),
            axes=dict(data["axes"]),
            attrs=dict(data.get("attrs") or {}),
            inputs=dict(data["inputs"]),
            outputs=dict(data["outputs"]),
            compare=dict(data.get("compare", {})),
            workloads=tuple(Workload(axes=dict(w["axes"])) for w in data["workloads"]),
            op_package=_op_package(path.parents[3]),
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SchemaError(f"{path}: not an AKLR schema: {error}") from None
    if not schema.workloads:
        raise SchemaError(f"{path}: the schema serves no workload")
    return schema


def family(schemas: list[Schema]) -> list[Schema]:
    """Schemas one kernel is scored on together: one contract, one op folder, each name once."""
    first = schemas[0]
    for schema in schemas[1:]:
        if (schema.contract_id, schema.op_package) != (first.contract_id, first.op_package):
            raise SchemaError(
                f"{schema.path}: {schema.contract_id} in {schema.op_package}, not {first.contract_id} in {first.op_package}: "
                "one kernel is scored on one contract's schemas"
            )
    names = [schema.name for schema in schemas]
    if len(set(names)) < len(names):
        raise SchemaError(f"a schema given twice: {', '.join(names)}")
    return schemas


# a schema of several variable axes: the one its rows are counted on, the first of these it has
_ROW_AXES = ("m", "n_tokens", "n_rows", "batch", "n_requests")


def keep_rows(schema: Schema, rows: list[int]) -> Schema:
    """The schema with only the workloads at these values of its row axis (its one variable axis, else the first of
    _ROW_AXES it has): a task held to a brief's first step. A value the schema does not list is a SchemaError."""
    axes = schema.variable_axes
    named = [axis for axis in _ROW_AXES if axis in axes]
    if len(axes) != 1 and not named:
        raise SchemaError(f"{schema.name}: no row axis among its variable axes {', '.join(axes)}")
    axis = axes[0] if len(axes) == 1 else named[0]
    listed = [w.axes[axis] for w in schema.workloads]
    missing = [row for row in rows if row not in listed]
    if missing:
        raise SchemaError(
            f"{schema.name}: no workload at {axis} = {', '.join(map(str, missing))}; it lists "
            f"{', '.join(map(str, listed))}"
        )
    return replace(schema, workloads=tuple(w for w in schema.workloads if w.axes[axis] in rows))
