# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The rules for the workloads in an operator's workloads/, which tell who writes a kernel what is met."""

import inspect
import json
import sys
from collections.abc import Iterator
from pathlib import Path

from aklr.core.operator import Operator
from aklr.evaluation.tasks.static_check.base import OperatorCheck


class WorkloadsMatchTheOperator(OperatorCheck):
    """Every workload in workloads/ is of an operator defined in the directory, and one its definition allows.

    Wrong:  workloads/a.json has "operator": "vllm.gelu@2", operator.py defines vllm.gelu@1
    Why:    nothing ever runs that workload.
    """

    def check(self, operator: type[Operator]) -> Iterator[str]:
        beside = {getattr(value, "name", None) for value in vars(sys.modules[operator.__module__]).values()}
        for file in sorted(Path(inspect.getfile(operator)).parent.glob("workloads/*.json")):
            try:
                workloads = json.loads(file.read_text())["workloads"]
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                yield f"workloads/{file.name} has no list of workloads: {type(e).__name__}: {e}"
                continue
            for data in workloads:
                if data.get("operator") not in beside:
                    yield f"workloads/{file.name}: no operator here is named {data.get('operator')!r}"
                elif data["operator"] == operator.name:
                    try:
                        operator.workload_from_json(data)
                    except ValueError as e:
                        yield f"workloads/{file.name}: {e}"
