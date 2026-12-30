#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Do the aiter files the book names as starting points exist in the aiter at hand?

    python maintenance/book_aiter_names.py                 # the aiter this Python imports
    python maintenance/book_aiter_names.py /path/to/aiter  # an aiter package folder

Reads analysis/aiter_kernels.json (the table of aiter's own kernels of each op). Exit 1 when
a named file is missing: the table then describes another aiter than the tasks run with. Needs no GPU.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

BOOK = Path(__file__).resolve().parent.parent


def aiter_root(argument: str | None) -> Path:
    if argument:
        return Path(argument)
    import importlib.util

    spec = importlib.util.find_spec("aiter")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("no aiter to check against: pass an aiter package folder")
    return Path(list(spec.submodule_search_locations)[0])


def main() -> int:
    root = aiter_root(sys.argv[1] if len(sys.argv) > 1 else None)
    table = json.loads((BOOK / "analysis" / "aiter_kernels.json").read_text())
    missing = [
        (op, entry["path"])
        for op, entries in table.items()
        if not op.startswith("_")
        for entry in entries
        if not (root / entry["path"]).is_file()
    ]
    named = sum(len(entries) for op, entries in table.items() if not op.startswith("_"))
    for op, path in missing:
        print(f"MISSING {op}: {path}")
    print(f"{named - len(missing)} of {named} named aiter files exist under {root}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
