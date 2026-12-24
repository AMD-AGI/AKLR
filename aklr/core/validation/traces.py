# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import json
import lzma
from collections.abc import Iterable, Iterator
from functools import cache
from itertools import pairwise
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from aklr.core.common import Registrable

if TYPE_CHECKING:
    import torch

    from aklr.core.contract.op import OpContract

DIRECTORY = "assets/traces"
SUFFIX = ".jsonl.xz"
LISTING = f"{DIRECTORY}/schemas.json"
ADAPTER = "trace.py"

Step = tuple[tuple[int, int], ...]


class TraceOp(Registrable):
    def calls(self, header: dict[str, Any], steps: tuple[Step, ...]) -> Iterator[dict[str, Any]]:
        raise NotImplementedError

    def work(self, call: dict[str, Any]) -> int:
        raise NotImplementedError

    def tensors(self, call: dict[str, Any], generator: torch.Generator) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def describe(self, call: dict[str, Any]) -> str:
        return json.dumps({k: v for k, v in call.items() if k not in ("axes", "trace")})


def write(path: Path, header: dict[str, Any], steps: Iterable[Step]) -> None:
    lines = [header, *([list(seq) for seq in step] for step in steps)]
    text = "".join(json.dumps(line, separators=(",", ":")) + "\n" for line in lines)
    path.write_bytes(lzma.compress(text.encode(), preset=9 | lzma.PRESET_EXTREME))


@cache
def read(root: Path, name: str) -> tuple[dict[str, Any], tuple[Step, ...]]:
    text = lzma.decompress((root / DIRECTORY / f"{name}{SUFFIX}").read_bytes())
    header, *steps = map(json.loads, text.splitlines())
    return header, tuple(tuple(map(tuple, step)) for step in steps)


def listings(text: str | None) -> dict[str, tuple[str, ...]]:
    if text is None:
        return {}
    return {name: tuple(traces) for name, traces in json.loads(text).items()}


@cache
def schemas(root: Path) -> dict[str, tuple[str, ...]]:
    path = root / LISTING
    return listings(path.read_text() if path.exists() else None)


def changed_schemas(root: Path, changed: Iterable[str], base_text: str | None) -> set[str]:
    base, head = listings(base_text), schemas(root)
    traces = {
        PurePosixPath(p).relative_to(DIRECTORY).as_posix().removesuffix(SUFFIX)
        for p in changed
        if p.startswith(f"{DIRECTORY}/") and p.endswith(SUFFIX)
    }
    return {
        name
        for name in base.keys() | head.keys()
        if base.get(name) != head.get(name) or traces & {*base.get(name, ()), *head.get(name, ())}
    }


def is_adapter(path: str) -> bool:
    return path.startswith("aklr/plugins/") and PurePosixPath(path).name == ADAPTER


def op_name(contract: OpContract) -> str:
    return contract.contract_id.split("@")[0]


def adapter(schema: OpContract, contract: OpContract) -> TraceOp:
    return _adapter(schema.op_type, op_name(contract))


@cache
def _adapter(op_type: str, op: str) -> TraceOp:
    from aklr.core.contract import locate

    locate.op_module(locate.op_package_of(op_type), ADAPTER.removesuffix(".py"))
    return TraceOp.resolve(op)()


def dispatch_key(contract: OpContract, axes: dict[str, int]) -> dict[str, int]:
    return {a: v for a, v in axes.items() if not contract.axes[a].any_size}


@cache
def _calls(root: Path, name: str, op: TraceOp) -> tuple[dict[str, Any], ...]:
    return tuple({**call, "trace": name} for call in op.calls(*read(root, name)))


def workload_calls(
    root: Path, schema: OpContract, contract: OpContract, axes: dict[str, int], count: int
) -> tuple[dict[str, Any], ...]:
    names = schemas(root).get(schema.name)
    if not names:
        return ()
    op, key = adapter(schema, contract), dispatch_key(contract, axes)
    at_key = sorted(
        (c for name in names for c in _calls(root, name, op) if c["axes"].items() >= key.items()),
        key=op.work,
    )
    if not at_key:
        return ()
    n, k = len(at_key), min(count, len(at_key))
    bounds = [i * n // k for i in range(k + 1)]
    picked = tuple(at_key[(lo + hi) // 2] for lo, hi in pairwise(bounds))
    for call in picked:
        sizes = axes | call["axes"]
        if not contract.domain.contains(schema.point_with_contract_id(sizes, contract.contract_id)):
            raise ValueError(
                f"{schema.name}: trace {call['trace']} has a call at {sizes} outside the contract"
            )
    return picked
