# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A model's daily e2e recipe and its AgentX points' recipe from the InferenceX lane its owners run (CPU).

python3 -m recipe_gen daily-recipe --inferencex DIR --lane ID --target T --family F --out FILE
[--agentx-points LIST --agentx-out FILE]: every source and deviation named in the recipes' notes."""

from __future__ import annotations

import argparse
import sys


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="recipe_gen", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    dr = sub.add_parser(
        "daily-recipe",
        help="a model's daily e2e recipe and AgentX recipe from an InferenceX lane, its sources and deviations named (CPU)",
    )
    from . import daily_recipe

    daily_recipe.add_arguments(dr)
    args = parser.parse_args(argv)
    if args.command == "daily-recipe":
        return daily_recipe.run(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
