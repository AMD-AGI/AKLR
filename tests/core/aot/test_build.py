# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import os
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import pytest

from aklr.core.aot import NeedsGpu, Outcome, Toolchain, Unit, build
from aklr.core.platform.device import DeviceTarget

_TARGET = DeviceTarget.from_names("gfx950", "MI355X")


def _cache(name: str) -> None:
    directory = Path(os.environ["AKLR_KERNEL_CACHE_DIR"])
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text("compiled")


def _raise() -> None:
    raise ValueError("no such tile")


def _need_a_gpu() -> None:
    raise NeedsGpu("a plan")


def _build(root: Path, *runs: Callable[[], None], timeout: float = 60.0) -> list[Outcome]:
    units = [Unit(f"unit-{i}", "hip", run) for i, run in enumerate(runs)]
    outcomes = build(units, _TARGET, root, workers=2, timeout=timeout)
    return sorted(outcomes, key=lambda outcome: outcome.name)


class TestBuild:
    def test_each_unit_runs_in_a_process_that_caches_under_the_root(self, tmp_path: Path) -> None:
        outcomes = _build(tmp_path, partial(_cache, "a"), partial(_cache, "b"))
        assert [(o.name, o.status) for o in outcomes] == [("unit-0", "built"), ("unit-1", "built")]
        directory = Path(Toolchain.cache_env(tmp_path)["AKLR_KERNEL_CACHE_DIR"])
        assert sorted(path.name for path in directory.iterdir()) == ["a", "b"]

    def test_a_failure_carries_its_reason_and_stops_no_other_unit(self, tmp_path: Path) -> None:
        failed, built = _build(tmp_path, _raise, partial(_cache, "a"))
        assert (failed.status, built.status) == ("failed", "built")
        assert failed.reason.endswith("ValueError: no such tile")

    def test_a_unit_that_needs_a_gpu_is_unsupported(self, tmp_path: Path) -> None:
        (outcome,) = _build(tmp_path, _need_a_gpu)
        assert outcome.status == "unsupported"
        assert outcome.reason.endswith("NeedsGpu: a plan")

    def test_a_unit_past_the_timeout_fails(self, tmp_path: Path) -> None:
        (outcome,) = _build(tmp_path, partial(time.sleep, 60), timeout=0.5)
        assert (outcome.status, outcome.reason) == ("failed", "ran for 0.5 s")

    def test_an_unknown_language_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="unknown Toolchain: 'cobol'"):
            next(build([Unit("unit", "cobol", _raise)], _TARGET, tmp_path, workers=1, timeout=1.0))
