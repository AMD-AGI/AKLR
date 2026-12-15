# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


from __future__ import annotations

import contextlib
import ctypes
import math
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import aklr
from aklr.core.contract.spec import axes_text
from aklr.core.validation.validators._extract._launch import _CONTENTS_LIMIT

if TYPE_CHECKING:
    from aklr.core.contract.op import OpContract
    from aklr.core.contract.spec import WorkloadSpec

__all__ = ["INDEX_DRAWS", "draw_index_inputs", "emulated_index_draws", "index_inputs"]

INDEX_DRAWS: Final = "index_draws.pt"
INDEX_DRAW_TIMEOUT_SECONDS: Final = 60.0
_INDEX_DTYPES: Final = ("int32", "uint32")


def index_inputs(schema: OpContract, workload: WorkloadSpec) -> list[str]:
    from aklr.core.validation.validators.contract_workload import ContractWorkload

    drawn = ContractWorkload.of(schema, workload.axes)
    return [
        name
        for name in drawn.distributions
        if drawn.point.dtypes[name] in _INDEX_DTYPES
        and math.prod(drawn.contract.storage_shape_of(name, drawn.point)) <= _CONTENTS_LIMIT
    ]


def emulated_index_draws(
    emulated: list[str],
    root: Path,
    schema_path: str,
    schema: OpContract,
    directory: Path,
    first: int,
    count: int,
) -> Path | None:
    from aklr.core.validation.validators._extract._extraction import PR_SET_PDEATHSIG

    drawn = directory / INDEX_DRAWS
    drawn.unlink(missing_ok=True)
    if not any(index_inputs(schema, workload) for workload in schema.workloads[first : first + count]):
        return None
    directory.mkdir(parents=True, exist_ok=True)
    python_path = os.pathsep.join(
        [str(Path(aklr.__file__).resolve().parents[1]), *filter(None, [os.environ.get("PYTHONPATH")])]
    )
    run = f"from {__name__} import draw_index_inputs; import sys; draw_index_inputs(*sys.argv[1:])"
    argv = [*emulated, sys.executable, "-c", run, str(root / schema_path), schema_path, str(directory)]
    argv += [str(first), str(count)]
    with (directory / "index_draws.log").open("w", encoding="utf-8") as log:
        drawing = subprocess.Popen(
            argv,
            env=os.environ | {"PYTHONPATH": python_path},
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            preexec_fn=lambda: ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, signal.SIGKILL),
        )
        try:
            drawing.wait(INDEX_DRAW_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            log.write(f"index draws: the emulated draw ran {INDEX_DRAW_TIMEOUT_SECONDS:.0f} s\n")
        finally:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(drawing.pid, signal.SIGKILL)
            drawing.wait()
    return drawn if drawn.is_file() else None


def draw_index_inputs(schema_file: str, schema_path: str, directory: str, first: str, count: str) -> None:
    import torch

    from aklr.core.contract import semantics
    from aklr.core.contract.registry import ContractRegistry
    from aklr.core.validation.validators.contract_workload import ContractWorkload

    schema = ContractRegistry.default().parse_schema(Path(schema_file).read_bytes(), schema_path)
    if not torch.cuda.is_available():
        raise RuntimeError("the emulated GPU is not available")
    draws: dict[str, dict[str, Any]] = {}
    for workload in schema.workloads[int(first) : int(first) + int(count)]:
        names = index_inputs(schema, workload)
        drawn = ContractWorkload.of(schema, workload.axes)
        values = semantics.row_major_inputs(
            drawn.schema_json,
            drawn.workload_json,
            {name: drawn.distributions[name] for name in names},
            input_set="trial 0",
            device="cuda",
        )
        draws[axes_text(workload.axes)] = {name: values[name].cpu() for name in names}
    written = Path(directory) / f"{INDEX_DRAWS}.partial"
    torch.save(draws, written)
    written.rename(Path(directory) / INDEX_DRAWS)
