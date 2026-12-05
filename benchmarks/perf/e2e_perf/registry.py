# SPDX-License-Identifier: MIT
"""Write each planned group's execution.json, its image as the registry reports it, for a sweep on SaFE.

A SaFE pod runs the pinned image itself and has no Docker to inspect it with, as the Docker launcher does.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from perf_utils.image import registry_inspection

from e2e_perf.model_config import group_path
from e2e_perf.utils import read_json, write_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m e2e_perf inspect-images", description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="the plan directory, with manifest.json")
    args = parser.parse_args(argv)
    try:
        manifest = read_json(args.plan / "manifest.json")
    except (OSError, ValueError) as error:
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    # an image the registry cannot report fails its own groups (in the manifest, as plan records a group it could
    # not resolve), not the plan: the other groups' execution.json are written and their sweeps run
    inspections: dict[str, dict | str] = {}
    failed = False
    for item in manifest["groups"]:
        if item["status"] != "planned":
            continue
        directory = args.plan / group_path(item["model"]["id"], item["target"]["id"], item["framework"]["id"])
        try:
            image = read_json(directory / "plan.json")["image"]["run"]
            if image not in inspections:
                try:
                    inspections[image] = registry_inspection(image)
                    print(f"{image}: image ID {inspections[image]['Id']}")
                except (
                    OSError,
                    RuntimeError,
                    ValueError,
                    KeyError,
                    TypeError,
                    subprocess.TimeoutExpired,
                ) as error:
                    inspections[image] = f"{type(error).__name__}: {error}"[:1000]
            inspection = inspections[image]
            if isinstance(inspection, str):
                raise RuntimeError(f"image {image}: {inspection}")
            write_json(directory / "execution.json", inspection)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
            item.update(status="resolve-failed", error=f"{type(error).__name__}: {error}"[:1000])
            print(
                f"ERROR [{group_path(item['model']['id'], item['target']['id'], item['framework']['id'])}]: "
                f"{item['error']}",
                file=sys.stderr,
            )
            failed = True
    if failed:
        write_json(args.plan / "manifest.json", manifest)
    return 0
