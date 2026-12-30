# SPDX-License-Identifier: MIT
"""Print where this process loads AKLR, its entry points of the named groups and, after `--`, the named packages from.
Run as a script, with a server's environment; it fails when an entry point or a dependency of AKLR is missing."""

import json
import sys
from importlib.metadata import distribution, entry_points, version
from importlib.util import find_spec
from pathlib import Path

from packaging.requirements import Requirement

import aklr

for requirement in map(Requirement, distribution("aklr").requires or []):
    installed = version(requirement.name)
    if not requirement.specifier.contains(installed, prereleases=True):
        sys.exit(f"this AKLR needs {requirement}, the image has {installed}")

arguments = sys.argv[1:]
split = arguments.index("--") if "--" in arguments else len(arguments)
files = {}
for group in arguments[:split]:
    (entry_point,) = entry_points(group=group, name="aklr")
    entry_point.load()
    files[group] = str(Path(sys.modules[entry_point.module].__file__).resolve())
# Not resolved: the files of a package's copy are links to the image's.
packages = {name: next(iter(find_spec(name).submodule_search_locations)) for name in arguments[split + 1 :]}
print(json.dumps({"aklr": str(Path(aklr.__file__).resolve()), "entry_points": files, "packages": packages}))
