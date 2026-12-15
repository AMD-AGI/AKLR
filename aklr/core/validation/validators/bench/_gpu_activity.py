###############################################################################
# SPDX-License-Identifier: MIT
#
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################


from __future__ import annotations

import statistics
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, Self

from aklr.core.common.frozen_model import frozen_dataclass

__all__ = ["GpuActivity", "GpuUtilization"]

_MAX_MISSED_SHARE: Final = 0.01


@frozen_dataclass
class GpuUtilization:
    window_secs: float
    samples: int
    busy_percent: dict[str, float]

    @property
    def mean_percent(self) -> float:
        return statistics.fmean(self.busy_percent.values())

    def summary(self) -> str:
        return (
            f"GPU busy {self.mean_percent:.1f}% on average over {len(self.busy_percent)} devices"
            f" and {self.window_secs:.0f} s ({self.samples} samples)"
        )

    def per_device(self) -> str:
        return ", ".join(f"{device} {percent:.1f}%" for device, percent in self.busy_percent.items())


class GpuActivity:
    def __init__(self, files: Mapping[str, Path], interval_secs: float = 1.0) -> None:
        self.files = dict(files)
        self.interval_secs = interval_secs
        self.readings: dict[str, list[float]] = {device: [] for device in self.files}
        self.samples = 0
        self.started = self.stopped = 0.0
        self._stop = threading.Event()
        self._sampler = threading.Thread(
            target=self._sample_until_stopped, name="aklr-gpu-activity", daemon=True
        )

    @classmethod
    def for_devices(cls, devices: Sequence[str]) -> GpuActivity:
        import torch

        files = {}
        try:
            for device in devices:
                properties = torch.cuda.get_device_properties(torch.device(device))
                function = f"{properties.pci_domain_id:04x}:{properties.pci_bus_id:02x}:{properties.pci_device_id:02x}.0"
                files[device] = Path("/sys/bus/pci/devices", function, "gpu_busy_percent")
        except (AssertionError, AttributeError, RuntimeError):
            return cls({})
        return cls(files)

    def __enter__(self) -> Self:
        self.started = time.monotonic()
        self._sample()
        self._sampler.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        self._sampler.join()
        self._sample()
        self.stopped = time.monotonic()

    def utilization(self) -> GpuUtilization | None:
        least_read = (1 - _MAX_MISSED_SHARE) * self.samples
        if not self.readings or any(len(readings) < least_read for readings in self.readings.values()):
            return None
        return GpuUtilization(
            window_secs=self.stopped - self.started,
            samples=self.samples,
            busy_percent={device: statistics.fmean(readings) for device, readings in self.readings.items()},
        )

    def _sample_until_stopped(self) -> None:
        while not self._stop.wait(self.interval_secs):
            self._sample()

    def _sample(self) -> None:
        self.samples += 1
        for device, path in self.files.items():
            try:
                self.readings[device].append(float(path.read_text()))
            except (OSError, ValueError):
                continue
