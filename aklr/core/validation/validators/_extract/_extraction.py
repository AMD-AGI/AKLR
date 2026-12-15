# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


from __future__ import annotations

import contextlib
import ctypes
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from pydantic import ValidationError

import aklr
from aklr.core.contract.spec import FrozenModel, axes_text
from aklr.core.platform.toolchain import unmet_requirement
from aklr.core.validation.validators._extract._extractor import IsaExtractor
from aklr.core.validation.validators._extract._index_draws import (
    INDEX_DRAWS,
    emulated_index_draws,
    index_inputs,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from aklr.core.contract.op import OpContract

__all__ = [
    "PR_SET_PDEATHSIG",
    "STARTUP_TIMEOUT_SECONDS",
    "WORKLOAD_TIMEOUT_SECONDS",
    "Extraction",
]

MANIFEST: Final = "extractions.jsonl"
PR_SET_PDEATHSIG: Final = 1
STARTUP_TIMEOUT_SECONDS: Final = 300.0
WORKLOAD_TIMEOUT_SECONDS: Final = 300
TIMED_OUT: Final = ("extract: the extractor ran ", "extract: the workload ran for ")


class Extraction(FrozenModel):
    schema_path: str
    axes: dict[str, int]
    kernel: str | None = None
    arch: str = ""
    isa_path: str | None = None
    launch: dict[str, Any] | None = None
    code_object_path: str | None = None
    capsule_path: str | None = None
    capsule_skip_reason: str = ""
    failure: str = ""

    @classmethod
    def of_schema(
        cls,
        root: Path,
        schema_path: str,
        schema: OpContract,
        directory: Path,
        first: int,
        count: int,
        device: str | None,
    ) -> list[Extraction]:
        workloads = schema.workloads[first : first + count]
        (directory / MANIFEST).unlink(missing_ok=True)
        (directory / INDEX_DRAWS).unlink(missing_ok=True)
        kernel = schema.kernel
        extractor = IsaExtractor.resolve(kernel.language) if kernel.language in IsaExtractor.names() else None
        unmet = unmet_requirement(kernel.requires)
        target = IsaExtractor.target(kernel)
        arch = target.arch if target is not None else ""
        if extractor is None:
            return cls._reported(
                directory, schema_path, workloads, arch, f"no extractor for {kernel.language}"
            )
        if unmet is not None:
            return cls._reported(directory, schema_path, workloads, arch, f"requires: {unmet}")
        if target is None:
            failure = "target: the kernel names no architecture to extract its ISA for"
            return cls._reported(directory, schema_path, workloads, arch, failure)
        emulator = shutil.which("rocjitsu")
        emulated: list[str] = []
        if device is None and emulator is not None:
            from aklr.core.validation.validators.sanitize import RocJitsuSanitizer

            config = RocJitsuSanitizer().config(target.arch)[0]
            if config is not None:
                emulated = [emulator, "--config", str(config), "--"]
        chunk = (root, schema_path, schema, arch, device)
        if extractor.NEEDS_A_GPU:
            return cls._extracted(extractor, emulated, *chunk, directory, first, count)
        if emulated and any(index_inputs(schema, workload) for workload in workloads):
            if emulated_index_draws(emulated, root, schema_path, schema, directory, first, count) is None:
                return cls._extracted(extractor, emulated, *chunk, directory, first, count)
        extractions = cls._extracted(extractor, [], *chunk, directory, first, count)
        if not emulated:
            return extractions
        failing = {
            axes_text(e.axes)
            for e in extractions
            if e.failure.startswith("extract: ") and not e.failure.startswith(TIMED_OUT)
        }
        indices = [index for index, workload in enumerate(workloads) if axes_text(workload.axes) in failing]
        if not indices:
            return extractions
        span = (first + indices[0], indices[-1] + 1 - indices[0])
        again = cls._extracted(extractor, emulated, *chunk, directory / "emulated", *span)
        for key in (axes_text(workloads[index].axes) for index in indices):
            redone = [e for e in again if axes_text(e.axes) == key]
            if not any(e.failure.startswith("extract: ") for e in redone):
                extractions = [e for e in extractions if axes_text(e.axes) != key] + redone
        return extractions

    @classmethod
    def _extracted(
        cls,
        extractor: type[IsaExtractor],
        emulated: list[str],
        root: Path,
        schema_path: str,
        schema: OpContract,
        arch: str,
        device: str | None,
        directory: Path,
        first: int,
        count: int,
    ) -> list[Extraction]:
        workloads = schema.workloads[first : first + count]
        (directory / MANIFEST).unlink(missing_ok=True)
        directory.mkdir(parents=True, exist_ok=True)
        python_path = os.pathsep.join(
            [str(Path(aklr.__file__).resolve().parents[1]), *filter(None, [os.environ.get("PYTHONPATH")])]
        )
        environment = extractor.environment(arch, directory) | {"PYTHONPATH": python_path}
        if device is not None:
            environment |= {"HIP_VISIBLE_DEVICES": device, "CUDA_VISIBLE_DEVICES": device}
        run = f"from {extractor.__module__} import {extractor.__name__} as extractor"
        run += f"; import sys; extractor(*sys.argv[1:]).extract_workloads(emulated={bool(emulated)})"
        argv = [*emulated, sys.executable, "-c", run, str(root / schema_path), schema_path, str(directory)]
        argv += [str(first), str(count)]
        timeout = STARTUP_TIMEOUT_SECONDS + WORKLOAD_TIMEOUT_SECONDS * len(workloads)
        crash = ""
        with (directory / "extractor.log").open("w", encoding="utf-8") as log:
            extracting = subprocess.Popen(
                argv,
                env=os.environ | environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                preexec_fn=lambda: ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, signal.SIGKILL),
            )
            try:
                extracting.wait(timeout)
            except subprocess.TimeoutExpired:
                crash = f"extract: the extractor ran {timeout:.0f} s"
            finally:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(extracting.pid, signal.SIGKILL)
                extracting.wait()
        if not crash and extracting.returncode:
            logged = (directory / "extractor.log").read_text(encoding="utf-8").strip().splitlines()
            crash = f"extract: the extractor exited {extracting.returncode}: {(logged or ['no message'])[-1]}"
        return cls._reported(directory, schema_path, workloads, arch, crash)

    @classmethod
    def _reported(
        cls, directory: Path, schema_path: str, workloads: Sequence[Any], arch: str, crash: str
    ) -> list[Extraction]:
        manifest = directory / MANIFEST
        lines = manifest.read_text(encoding="utf-8").splitlines() if manifest.is_file() else []
        extractions = []
        for line in filter(None, lines):
            with contextlib.suppress(ValidationError):
                extractions.append(cls.model_validate_json(line))
        extracted = {axes_text(c.axes) for c in extractions}
        return extractions + [
            cls(
                schema_path=schema_path,
                axes=w.axes,
                arch=arch,
                failure=crash or "extract: the extractor reported nothing",
            )
            for w in workloads
            if axes_text(w.axes) not in extracted
        ]
