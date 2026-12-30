# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Write each planned group's execution.json, its image as the registry reports it, for a sweep in the image.

A sweep job runs in a container of the pinned image and has no Docker to inspect it with, as the Docker launcher
does.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from utils.files import read_json, write_json
from utils.image import registry_inspection


def main(argv: list[str] | None, package: str, group_path: Callable[[str, str, str], Path]) -> int:
    """``python3 -m <package> inspect-images``; ``group_path`` locates a group's directory in the plan."""
    parser = argparse.ArgumentParser(prog=f"python3 -m {package} inspect-images", description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="the plan directory, with manifest.json")
    args = parser.parse_args(argv)
    inspections: dict[str, dict] = {}
    try:
        for item in read_json(args.plan / "manifest.json")["groups"]:
            if item["status"] != "planned":
                continue
            directory = args.plan / group_path(
                item["model"]["id"], item["target"]["id"], item["framework"]["id"]
            )
            image = read_json(directory / "plan.json")["image"]["run"]
            if image not in inspections:
                inspections[image] = registry_inspection(image)
                print(f"{image}: image ID {inspections[image]['Id']}")
            write_json(directory / "execution.json", inspections[image])
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as error:
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0
