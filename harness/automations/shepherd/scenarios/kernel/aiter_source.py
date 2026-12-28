"""Print which AITER, and with it which FlyDSL, a campaign's kernels are written on: that of the image, or stack.json's.

AKLR serves no kernel that requires a newer toolchain than the installed one. The kernels of an inference request are
therefore written on the AITER that the recipe of its workload names. All others are compared with stack.json's, as in CI.
"""

import json
import os
from pathlib import Path


def aiter_source(code, branch, workload):
    """`image` or `stack`, for the checkout `code` and the inputs `branch` and `workload`. Raises ValueError."""
    if not workload:
        if branch:
            raise ValueError("a run on a branch needs `workload`, which says which AITER the kernels run on")
        return "stack"
    try:
        model, gpu, framework, _ = workload.split("/")
        recipes = Path(code, "benchmarks/e2e_perf/recipes")
        (recipe,) = recipes.glob(f"*/{gpu}/{framework}/serving.{model}.json")
    except ValueError as error:
        raise ValueError(f"workload has no end-to-end recipe: {workload!r}") from error
    return json.loads(recipe.read_text()).get("aiter", "image")


if __name__ == "__main__":
    print(aiter_source(os.environ["CODE_UNDER_WORK"], os.environ["CODE_BRANCH"], os.environ["WORKLOAD"]))
