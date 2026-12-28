# SPDX-License-Identifier: MIT
"""Print where this process loads AKLR and its entry points of the named groups from. Run as a script, with a
server's environment; it fails when an entry point or a dependency of AKLR is missing."""

import json
import sys
from importlib.metadata import distribution, entry_points, version
from pathlib import Path

from packaging.requirements import Requirement

import aklr

for requirement in map(Requirement, distribution("aklr").requires or []):
    installed = version(requirement.name)
    if not requirement.specifier.contains(installed, prereleases=True):
        sys.exit(f"this AKLR needs {requirement}, the image has {installed}")

files = {}
for group in sys.argv[1:]:
    (entry_point,) = entry_points(group=group, name="aklr")
    entry_point.load()
    files[group] = str(Path(sys.modules[entry_point.module].__file__).resolve())
print(json.dumps({"aklr": str(Path(aklr.__file__).resolve()), "entry_points": files}))
