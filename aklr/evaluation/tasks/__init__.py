# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from aklr.evaluation.tasks.base import Task
from aklr.evaluation.tasks.correctness import CorrectnessTask
from aklr.evaluation.tasks.cudagraph import CudagraphTask
from aklr.evaluation.tasks.performance import PerformanceTask
from aklr.evaluation.tasks.race import RaceTask
from aklr.evaluation.tasks.static_check import StaticCheckTask
from aklr.evaluation.tasks.torch_compile import TorchCompileTask
from aklr.evaluation.tasks.waitcheck import WaitcheckTask

TASKS: dict[str, Task] = {
    task.name: task
    for task in (
        StaticCheckTask(),
        CorrectnessTask(),
        CudagraphTask(),
        TorchCompileTask(),
        PerformanceTask(),
        # last: a task that fails ends the kernel's evaluation, and these only report
        WaitcheckTask(),
        RaceTask(),
    )
}
