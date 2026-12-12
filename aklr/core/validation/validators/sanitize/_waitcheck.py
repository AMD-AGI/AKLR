# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


from __future__ import annotations

import contextlib
import functools
import json
import os
import re
import shutil
import signal
import subprocess
import threading
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Self

from aklr.core.validation.validators.sanitize._sanitizer import Sanitizer, ended, file_digest
from aklr.core.validation.validators.sanitize._verdict import SanitizeCheckResult, SanitizeIssue

if TYPE_CHECKING:
    from collections.abc import Mapping

    from aklr.core.validation.validators._extract import Extraction

__all__ = ["WAITCHECK_SECONDS", "WaitCheckRun", "WaitCheckSanitizer"]

WAITCHECK_SECONDS: Final = 120.0
_CLEAN: Final = 0
_HAZARDS: Final = 4
_UNFINISHED: Final = {1: "incomplete", 2: "unsupported"}
_NAMES: Final = ("kernel", "symbol", "function", "kernel_name")
_MESSAGES: Final = ("message", "description", "diagnostic", "detail", "text")
_NAMED: Final = re.compile(r"\b(?:kernel|symbol)=(\S+)")


@dataclass(frozen=True)
class WaitCheckRun:
    failure: str = ""
    hazards: tuple[tuple[frozenset[str], str], ...] = ()
    reported: bool = False

    def of(self, kernel: str | None) -> list[str]:
        return [text for names, text in self.hazards if kernel is None or not names or kernel in names]


def _hazard(record: dict[str, Any]) -> tuple[frozenset[str], str]:
    names = frozenset(record[key] for key in _NAMES if isinstance(record.get(key), str))
    message = next((record[key] for key in _MESSAGES if isinstance(record.get(key), str)), None)
    message = message or json.dumps(record, sort_keys=True)
    pc = record.get("pc") if record.get("pc") is not None else record.get("section_offset_hex")
    instruction = record.get("instruction")
    where = " ".join(
        filter(
            None,
            [
                f"{pc:#x}" if isinstance(pc, int) else str(pc or ""),
                f"`{instruction}`" if isinstance(instruction, str) and instruction else "",
            ],
        )
    )
    return names, f"{where}: {message}" if where else message


class WaitCheckSanitizer(Sanitizer, name="rj_waitcheck"):
    granularity = "code_object"

    def __init__(self, seconds: float = WAITCHECK_SECONDS) -> None:
        self._seconds = seconds
        self._directory: Path | None = None
        self._lock = threading.Lock()
        self._runs: dict[tuple[str, str], Future[WaitCheckRun]] = {}

    @classmethod
    def configured(cls, options: Mapping[str, Any]) -> Self:
        return cls(options.get("waitcheck_seconds", WAITCHECK_SECONDS))

    @functools.cached_property
    def _binary(self) -> str | None:
        return shutil.which("rj_waitcheck")

    @property
    def description(self) -> str:
        return self._binary or "the rj_waitcheck binary is not on PATH"

    def prepare(self, directory: Path) -> None:
        with self._lock:
            self._directory = directory
            self._runs.clear()

    def check(self, extraction: Extraction, directory: Path) -> SanitizeCheckResult:
        run = self._run(extraction, directory)
        if run.failure:
            return SanitizeCheckResult(status="unchecked", detail=run.failure)
        found = run.of(extraction.kernel)
        if not found and run.reported and not run.hazards:
            found = ["rj_waitcheck reported hazards without listing one"]
        if found:
            return SanitizeCheckResult(
                status="rejected",
                issues=tuple(SanitizeIssue(category="wait_hazard", summary=text) for text in found),
            )
        return SanitizeCheckResult(status="clean")

    def _run(self, extraction: Extraction, directory: Path) -> WaitCheckRun:
        if self._binary is None:
            return WaitCheckRun(failure="no-waitcheck: the rj_waitcheck binary is not on PATH")
        if extraction.code_object_path is None:
            return WaitCheckRun(failure="no-code-object: the extraction kept no code object of the kernel")
        if not extraction.arch:
            return WaitCheckRun(failure="no-target: the extraction names no architecture to check for")
        try:
            key = (file_digest(extraction.code_object_path), extraction.arch)
        except OSError as e:
            return WaitCheckRun(failure=f"no-code-object: {e}")
        with self._lock:
            future = self._runs.get(key)
            owner = future is None
            if future is None:
                future = self._runs[key] = Future()
            where = self._directory or directory
        if owner:
            try:
                future.set_result(self._checked(Path(extraction.code_object_path), where, *key))
            except BaseException as error:
                future.set_exception(error)
                raise
        return future.result()

    def _checked(self, code_object: Path, directory: Path, digest: str, arch: str) -> WaitCheckRun:
        directory.mkdir(parents=True, exist_ok=True)
        diagnostics = directory / f"{digest[:16]}-{arch}.jsonl"
        argv = [
            str(self._binary),
            "--target",
            arch,
            "--diagnostics-jsonl",
            str(diagnostics),
            str(code_object),
        ]
        checking = subprocess.Popen(
            argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True
        )
        try:
            out, err = checking.communicate(timeout=self._seconds)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(checking.pid, signal.SIGKILL)
            checking.communicate()
            return WaitCheckRun(failure=f"timeout: rj_waitcheck ran {self._seconds:g} s")
        if checking.returncode == _CLEAN:
            return WaitCheckRun()
        if checking.returncode in _UNFINISHED:
            lines = [line.strip() for line in (err or out).splitlines() if line.strip()]
            said = lines[-1] if lines else f"rj_waitcheck exited {checking.returncode}"
            return WaitCheckRun(failure=f"{_UNFINISHED[checking.returncode]}: {said}")
        if checking.returncode != _HAZARDS:
            return WaitCheckRun(failure=ended("rj_waitcheck", checking.returncode, err or out))
        hazards = []
        written = diagnostics.read_text(encoding="utf-8").splitlines() if diagnostics.is_file() else []
        for line in filter(str.strip, written):
            with contextlib.suppress(ValueError):
                record = json.loads(line)
                if isinstance(record, dict):
                    hazards.append(_hazard(record))
        if not hazards:
            hazards = [
                (frozenset(_NAMED.findall(line)), line.strip()) for line in out.splitlines() if line.strip()
            ]
        return WaitCheckRun(hazards=tuple(hazards), reported=True)
