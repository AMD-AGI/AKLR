# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


from __future__ import annotations

import contextlib
import functools
import hashlib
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

from aklr.core.validation.validators.sanitize._replay import ReplayLauncher
from aklr.core.validation.validators.sanitize._sanitizer import Sanitizer, ended, file_digest
from aklr.core.validation.validators.sanitize._verdict import SanitizeCheckResult, SanitizeIssue

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from aklr.core.validation.validators._extract import Extraction

__all__ = ["RACE_FEATURE", "ROCJITSU_SECONDS", "Race", "RocJitsuFeature", "RocJitsuSanitizer", "races"]

ROCJITSU_SECONDS: Final = 600.0
_CONFIGS: Final = {"gfx950": ("gfx950_mi350x.json", "gfx950_cdna4.json")}
_REGISTERS: Final = frozenset({"VGPR", "ACC_VGPR", "SGPR", "TTMP", "EXEC", "FLAT_SCRATCH"})
_HEADER: Final = re.compile(r"^\s*(?:\[[^\]]*\]\s*)?RACE\s+(\S.*)$")
_FIELD: Final = re.compile(r"(\w+)=(\S*)")
_TRACE_ROW: Final = re.compile(r"^(?:==>\s+)?0x[0-9a-fA-F]+\s|^PC\s+Instruction$")
_NOTE: Final = re.compile(r"barrier|writer", re.IGNORECASE)
_CAPSULE_FIELDS: Final = (
    "kernel",
    "arch",
    "grid",
    "block",
    "dynamic_shared_bytes",
    "kernarg_hex",
    "pointer_patches",
)


@dataclass(frozen=True)
class Race:
    fields: dict[str, str]
    lines: tuple[str, ...]

    @property
    def kind(self) -> str:
        return self.fields.get("type", "?").upper()

    @property
    def category(self) -> str:
        if self.kind == "LDS":
            return "lds_race"
        if self.kind in _REGISTERS:
            return "register_race"
        return f"{self.kind.lower()}_race"

    @property
    def summary(self) -> str:
        heading = next((line for line in self.lines if line.startswith("Race on ")), "")
        heading = heading or " ".join(f"{name}={value}" for name, value in self.fields.items())
        notes = [
            line
            for line in self.lines
            if line != heading and _TRACE_ROW.search(line) is None and _NOTE.search(line) is not None
        ]
        return "; ".join([heading, *notes])


def races(log: str) -> tuple[Race, ...]:
    found: list[tuple[dict[str, str], list[str]]] = []
    inside = False
    for line in log.splitlines():
        header = _HEADER.match(line)
        if header is not None:
            found.append((dict(_FIELD.findall(header[1])), []))
            inside = True
        elif line.strip() == "END_RACE":
            inside = False
        elif inside and line.strip():
            found[-1][1].append(line.strip())
    return tuple(Race(fields, tuple(lines)) for fields, lines in found)


@dataclass(frozen=True)
class RocJitsuFeature:
    name: str
    config: Mapping[str, Any]
    extract: Callable[[str], tuple[SanitizeIssue, ...]]


RACE_FEATURE: Final = RocJitsuFeature(
    name="race",
    config={"wait_checking": "on", "require_all_plugins": True, "plugins": {"race": {"lds_waw": True}}},
    extract=lambda log: tuple(
        SanitizeIssue(category=race.category, summary=race.summary) for race in races(log)
    ),
)


def _merged(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for name, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(name), dict):
            merged[name] = _merged(merged[name], value)
        else:
            merged[name] = value
    return merged


def _attested(log: str, kernel: str) -> bool:
    name = re.escape(kernel)
    named = rf"^\[rocjitsu\] Kernel dispatch:\s*(?:\"{name}\"|{name}(?=\s|$))"
    symbol = rf"^\[rocjitsu\] Kernel dispatch:.*\ssymbol=\"{name}(?:\.kd)?\""
    return any(re.search(pattern, log, re.MULTILINE) for pattern in (named, symbol))


def _fingerprint(capsule_path: str) -> str:
    capsule = json.loads(Path(capsule_path).read_text(encoding="utf-8"))
    launch = {name: capsule[name] for name in _CAPSULE_FIELDS}
    launch["code_object"] = file_digest(capsule["code_object_path"])
    launch["arrays"] = [
        [array["name"], array["size_bytes"], array["blob_path"] and file_digest(array["blob_path"])]
        for array in capsule["arrays"]
    ]
    return hashlib.sha256(json.dumps(launch, sort_keys=True).encode()).hexdigest()


class RocJitsuSanitizer(Sanitizer, name="rocjitsu"):
    granularity = "launch"

    def __init__(
        self,
        seconds: float = ROCJITSU_SECONDS,
        max_concurrent: int | None = None,
        features: Sequence[RocJitsuFeature] = (RACE_FEATURE,),
    ) -> None:
        self._seconds = seconds
        self._slots = threading.Semaphore(max_concurrent or min(8, max(1, (os.cpu_count() or 1) // 8)))
        self._features = tuple(features)
        self._lock = threading.Lock()
        self._configs: set[str] = set()
        self._replays: dict[str, Future[SanitizeCheckResult]] = {}
        self._launcher: ReplayLauncher | None = None

    @classmethod
    def configured(cls, options: Mapping[str, Any]) -> Self:
        return cls(options.get("rocjitsu_seconds", ROCJITSU_SECONDS), options.get("rocjitsu_max_concurrent"))

    @functools.cached_property
    def _binary(self) -> str | None:
        return shutil.which("rocjitsu")

    @property
    def description(self) -> str:
        if self._binary is None:
            return "the rocjitsu binary is not on PATH"
        with self._lock:
            configs = sorted(self._configs)
        return self._binary + (f" with {', '.join(configs)}" if configs else "")

    def prepare(self, directory: Path) -> None:
        with self._lock:
            self._configs.clear()
            self._replays.clear()
            self._launcher = ReplayLauncher(directory / "launcher")

    def config(self, arch: str) -> tuple[Path | None, str]:
        if not arch:
            return None, "no-config: the extraction names no architecture to emulate"
        directory = Path(self._binary or "").resolve().parents[1] / "share" / "rocjitsu" / "configs"
        candidates = [directory / name for name in _CONFIGS.get(arch, ())]
        candidates += sorted(directory.glob(f"{arch}_*.json"))
        found = next((candidate for candidate in candidates if candidate.is_file()), None)
        if found is None:
            return None, f"no-config: no rocJITsu config for {arch} in {directory}"
        return found, ""

    def check(self, extraction: Extraction, directory: Path) -> SanitizeCheckResult:
        if self._binary is None:
            return SanitizeCheckResult(
                status="unchecked", detail="no-rocjitsu: the rocjitsu binary is not on PATH"
            )
        if extraction.capsule_path is None:
            return SanitizeCheckResult(
                status="unchecked",
                detail=extraction.capsule_skip_reason
                or "no-capsule: the extraction captured no launch to replay",
            )
        base, failure = self.config(extraction.arch)
        if base is None:
            return SanitizeCheckResult(status="unchecked", detail=failure)
        try:
            key = _fingerprint(extraction.capsule_path)
        except (OSError, ValueError, KeyError, TypeError) as e:
            return SanitizeCheckResult(status="unchecked", detail=f"no-capsule: {type(e).__name__}: {e}")
        with self._lock:
            future = self._replays.get(key)
            owner = future is None
            if future is None:
                future = self._replays[key] = Future()
        if owner:
            try:
                future.set_result(self._replayed(extraction, base, directory))
            except BaseException as error:
                future.set_exception(error)
                raise
        return future.result()

    def _replayed(self, extraction: Extraction, base: Path, directory: Path) -> SanitizeCheckResult:
        with self._lock:
            launcher = self._launcher = self._launcher or ReplayLauncher(directory / "launcher")
        launcher_path, failure = launcher.built()
        if launcher_path is None:
            return SanitizeCheckResult(status="unchecked", detail=failure)
        try:
            settings = json.loads(base.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            return SanitizeCheckResult(status="unchecked", detail=f"no-config: {base}: {e}")
        with self._lock:
            self._configs.add(str(base))
        for feature in self._features:
            settings = _merged(settings, feature.config)
        if isinstance(settings.get("sinks"), dict):
            settings["sinks"] = settings["sinks"] | {"dir": str(directory)}
        directory.mkdir(parents=True, exist_ok=True)
        config = directory / "config.json"
        config.write_text(json.dumps(settings, indent=1), encoding="utf-8")
        argv = [str(self._binary), "--config", str(config), "--", launcher_path, str(extraction.capsule_path)]
        with self._slots:
            replaying = subprocess.Popen(
                argv,
                cwd=directory,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                out, err = replaying.communicate(timeout=self._seconds)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(replaying.pid, signal.SIGKILL)
                replaying.communicate()
                return SanitizeCheckResult(
                    status="unchecked", detail=f"timeout: rocjitsu ran {self._seconds:g} s"
                )
            finally:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(replaying.pid, signal.SIGKILL)
        sunk = directory / "race.log"
        log = out + err + (sunk.read_text(encoding="utf-8", errors="replace") if sunk.is_file() else "")
        (directory / "rocjitsu.log").write_text(log, encoding="utf-8")
        issues = tuple(issue for feature in self._features for issue in feature.extract(log))
        crashed = ended("rocjitsu", replaying.returncode, err or out) if replaying.returncode else ""
        if issues:
            return SanitizeCheckResult(status="rejected", detail=crashed, issues=issues)
        if crashed:
            return SanitizeCheckResult(status="unchecked", detail=crashed)
        if not _attested(log, str(extraction.kernel)):
            return SanitizeCheckResult(
                status="unchecked", detail=f"unattested: rocjitsu showed no dispatch of {extraction.kernel}"
            )
        return SanitizeCheckResult(status="clean")
