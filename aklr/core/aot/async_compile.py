# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
from collections.abc import Callable, Hashable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from threading import Lock
from typing import Any, Self


class AsyncCompile:
    def __init__(self, workers: int) -> None:
        self._pool = ThreadPoolExecutor(max_workers=workers)
        self._futures: dict[Hashable, Future[Any]] = {}
        self._lock = Lock()
        self._closed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        with self._lock:
            self._closed = True
        self._pool.shutdown()

    def submit(self, key: Hashable, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future[Any]:
        with self._lock:
            if self._closed:
                raise RuntimeError("AsyncCompile is closed")
            if key not in self._futures:
                self._futures[key] = self._pool.submit(fn, *args, **kwargs)
            return self._futures[key]

    def wait(self) -> None:
        with self._lock:
            futures = list(self._futures.values())
        wait(futures)
        for future in futures:
            future.result()
