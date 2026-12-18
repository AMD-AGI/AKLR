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

if TYPE_CHECKING:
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
    needs_runtime: bool = False
    emulated: bool = False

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
        *,
        replay: bool = True,
    ) -> list[Extraction]:
        workloads = schema.workloads[first : first + count]
        kernel = schema.kernel
        extractor = IsaExtractor.resolve(kernel.language) if kernel.language in IsaExtractor.names() else None
        unmet = unmet_requirement(kernel.requires)
        target = IsaExtractor.target(kernel)
        crash = ""
        extractions = []
        if extractor is None:
            crash = f"no extractor for {kernel.language}"
        elif unmet is not None:
            crash = f"requires: {unmet}"
        elif target is None:
            crash = "target: the kernel names no architecture to extract its ISA for"
        else:
            prefix = _emulator(target.arch) if device is None else []
            indices = list(range(first, first + len(workloads)))

            def capture(where: Path, selected: list[int], runtime: list[str]) -> tuple[list[Extraction], str]:
                where.mkdir(parents=True, exist_ok=True)
                environment = extractor.environment(target.arch, where)
                environment["PYTHONPATH"] = os.pathsep.join(
                    [
                        str(Path(aklr.__file__).resolve().parents[1]),
                        *filter(None, [os.environ.get("PYTHONPATH")]),
                    ]
                )
                if device is not None:
                    environment |= {"HIP_VISIBLE_DEVICES": device, "CUDA_VISIBLE_DEVICES": device}
                run = f"from {extractor.__module__} import {extractor.__name__} as extractor"
                run += (
                    f"; import sys; extractor(*sys.argv[1:]).extract_workloads(emulated={bool(runtime)},"
                    f" indices={selected}, device_rng={bool(prefix and not runtime)}, replay={replay})"
                )
                argv = [*runtime, sys.executable, "-c", run, str(root / schema_path), schema_path, str(where)]
                error = _run([*argv, str(first), str(count)], environment, where, len(selected))
                return _records(where), error

            if prefix and extractor.DEVICE_LAUNCH:
                extractions, crash = capture(directory, indices, prefix)
            else:
                extractions, crash = capture(directory, indices, [])
                missing = {axes_text(e.axes) for e in extractions if e.needs_runtime}
                if prefix and missing:
                    selected = [i for i in indices if axes_text(schema.workloads[i].axes) in missing]
                    retried, error = capture(directory / "runtime", selected, prefix)
                    captured = {axes_text(e.axes) for e in retried if e.launch}
                    compiled = {axes_text(e.axes) for e in retried if e.code_object_path}
                    extractions = [
                        e
                        for e in extractions
                        if axes_text(e.axes) not in captured
                        and not (e.needs_runtime and not e.launch and axes_text(e.axes) in compiled)
                    ]
                    extractions.extend(retried)
                    crash = crash or error
        extracted = {axes_text(c.axes) for c in extractions}
        return extractions + [
            cls(
                schema_path=schema_path,
                axes=w.axes,
                arch=target.arch if target is not None else "",
                failure=crash or "extract: the extractor reported nothing",
            )
            for w in workloads
            if axes_text(w.axes) not in extracted
        ]


def _emulator(arch: str) -> list[str]:
    from aklr.core.validation.validators.sanitize import RocJitsuSanitizer

    if binary := shutil.which("rocjitsu"):
        config, _ = RocJitsuSanitizer().config(arch)
        if config is not None:
            return [binary, "--config", str(config), "--"]
    return []


def _records(directory: Path) -> list[Extraction]:
    manifest = directory / MANIFEST
    records = []
    if manifest.is_file():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            with contextlib.suppress(ValidationError):
                records.append(Extraction.model_validate_json(line))
    return records


def _run(argv: list[str], environment: dict[str, str], directory: Path, count: int) -> str:
    (directory / MANIFEST).unlink(missing_ok=True)
    timeout = STARTUP_TIMEOUT_SECONDS + WORKLOAD_TIMEOUT_SECONDS * count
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
            return f"extract: the extractor ran {timeout:.0f} s"
        finally:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(extracting.pid, signal.SIGKILL)
            extracting.wait()
    if extracting.returncode:
        logged = (directory / "extractor.log").read_text(encoding="utf-8").strip().splitlines()
        return f"extract: the extractor exited {extracting.returncode}: {(logged or ['no message'])[-1]}"
    return ""
