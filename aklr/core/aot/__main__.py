# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The process :func:`aklr.core.aot.build` compiles a unit in; the unit is on stdin."""

import pickle
import sys
import traceback

from aklr.core.aot import NeedsGpu, Toolchain
from aklr.core.aot._build import UNSUPPORTED

if __name__ == "__main__":
    target, unit = pickle.load(sys.stdin.buffer)
    try:
        with Toolchain.resolve(unit.language).compile_only(target):
            unit.run()
    except NeedsGpu:
        traceback.print_exc()
        sys.exit(UNSUPPORTED)
