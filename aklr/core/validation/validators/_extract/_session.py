# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


from __future__ import annotations

import contextlib
import shutil
import tempfile
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Final, TypeVar

from aklr.core.contract.registry import ContractRegistry
from aklr.core.platform.device import physical_device
from aklr.core.validation.validators._extract._extraction import Extraction
from aklr.core.validation.validators._extract._hip import HipIsaExtractor
from aklr.core.validation.validators.report._finding import Finding, FindingCode

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from aklr.core.contract.op import OpContract
    from aklr.core.validation.validators.validation_scope import ValidationScope

__all__ = ["WORKLOADS_PER_EXTRACTOR", "ExtractionSession"]

WORKLOADS_PER_EXTRACTOR: Final = 4
_CPU_WORKLOADS_PER_EXTRACTOR: Final = 16
_Judged = TypeVar("_Judged")


class ExtractionSession:
    _current: ClassVar[ContextVar[ExtractionSession | None]] = ContextVar("extraction_session", default=None)

    def __init__(self, *, replay: bool = True) -> None:
        self._replay = replay
        self._build_failures: dict[str, str] = {}
        self._lock = threading.Lock()
        self._directory: Path | None = None
        self._extracted: dict[tuple[Any, ...], Future[list[Extraction]]] = {}

    @classmethod
    @contextlib.contextmanager
    def shared(cls, *, replay: bool = True) -> Iterator[ExtractionSession]:
        session = cls(replay=replay)
        token = cls._current.set(session)
        try:
            yield session
        finally:
            cls._current.reset(token)
            session.close()

    @classmethod
    @contextlib.contextmanager
    def joined(cls, *, replay: bool = False) -> Iterator[ExtractionSession]:
        session = cls._current.get()
        if session is not None:
            yield session
            return
        with cls.shared(replay=replay) as own:
            yield own

    @property
    def directory(self) -> Path:
        with self._lock:
            if self._directory is None:
                self._directory = Path(tempfile.mkdtemp(prefix="aklr_extract_"))
            return self._directory

    def close(self) -> None:
        with self._lock:
            directory, self._directory = self._directory, None
            self._extracted.clear()
            self._build_failures.clear()
        if directory is not None:
            shutil.rmtree(directory, ignore_errors=True)

    @staticmethod
    def schema_directory(schema_path: str) -> str:
        return "-".join(Path(schema_path).parts[-3:]).removesuffix(".json")

    @staticmethod
    def kernel_schemas(scope: ValidationScope) -> tuple[dict[str, OpContract], list[Finding]]:
        registry = ContractRegistry.default()
        schemas, invalid = {}, []
        for path in scope.bench_paths:
            schema_path = scope.relative_path(path)
            try:
                schema = registry.parse_schema(path.read_bytes(), schema_path)
            except ValueError as error:
                invalid.append(
                    Finding(
                        code=FindingCode.SCHEMA_INVALID,
                        schema_path=schema_path,
                        workload=None,
                        detail=str(error),
                    )
                )
                continue
            if schema.kernel.sources:
                schemas[schema_path] = schema
        return schemas, invalid

    def extracted(
        self,
        extractor: Callable[..., list[Extraction]],
        root: Path,
        schema_path: str,
        schema: OpContract,
        first: int,
        device: str | None,
    ) -> list[Extraction]:
        count = _CPU_WORKLOADS_PER_EXTRACTOR if device is None else WORKLOADS_PER_EXTRACTOR
        key = (extractor, schema_path, first, count, device)
        with self._lock:
            future = self._extracted.get(key)
            owner = future is None
            if future is None:
                future = self._extracted[key] = Future()
        if owner:
            directory = self.directory / "extract" / self.schema_directory(schema_path) / str(first)
            try:
                args = (root, schema_path, schema, directory, first, count, device)
                if (
                    device is None
                    and extractor == Extraction.of_schema
                    and schema_path in self._build_failures
                ):
                    future.set_result(
                        [
                            Extraction(
                                schema_path=schema_path,
                                axes=w.axes,
                                failure=self._build_failures[schema_path],
                            )
                            for w in schema.workloads[first : first + count]
                        ]
                    )
                elif extractor == Extraction.of_schema:
                    future.set_result(extractor(*args, replay=self._replay))
                else:
                    future.set_result(extractor(*args))
            except BaseException as error:
                with self._lock:
                    self._extracted.pop(key, None)
                future.set_exception(error)
                raise
        return future.result()

    def judged(
        self,
        root: Path,
        schemas: dict[str, OpContract],
        extractor: Callable[..., list[Extraction]],
        devices: Sequence[int],
        n_workers: int,
        judge: Callable[[Extraction], _Judged],
    ) -> tuple[_Judged, ...]:
        count = WORKLOADS_PER_EXTRACTOR if devices else _CPU_WORKLOADS_PER_EXTRACTOR
        if not devices and extractor == Extraction.of_schema:
            pending = {
                path: schema
                for path, schema in schemas.items()
                if (extractor, path, 0, count, None) not in self._extracted
            }
            self._build_failures.update(HipIsaExtractor.precompile(pending, n_workers))
        parts = [
            (ordinal, schema_path, first)
            for ordinal, (schema_path, first) in enumerate(
                (schema_path, first)
                for schema_path, schema in schemas.items()
                for first in range(0, len(schema.workloads), count)
            )
        ]

        def device(ordinal: int) -> str | None:
            return physical_device(f"cuda:{devices[ordinal % len(devices)]}") if devices else None

        with ThreadPoolExecutor(n_workers) as extractors, ThreadPoolExecutor(n_workers) as judges:
            judging = extractors.map(
                lambda part: [
                    judges.submit(judge, extraction)
                    for extraction in self.extracted(
                        extractor, root, part[1], schemas[part[1]], part[2], device(part[0])
                    )
                ],
                parts,
            )
            try:
                return tuple(judged.result() for of_part in judging for judged in of_part)
            except BaseException:
                extractors.shutdown(wait=False, cancel_futures=True)
                judges.shutdown(wait=False, cancel_futures=True)
                raise
