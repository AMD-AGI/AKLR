# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import sys
from pathlib import Path

# The benchmarks import one another as top-level packages (e2e_perf, agentx, utils, ...), from benchmarks/, as
# `python3 -m e2e_perf` there does; the tests' helpers (e2e_results, ...) are imported from here.
sys.path[:0] = [str(Path(__file__).parents[1]), str(Path(__file__).parent)]
