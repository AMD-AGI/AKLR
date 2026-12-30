#!/usr/bin/env bash
# Install FlyDSL 0.5.1 where the environment's does not meet AKLR's requirement in pyproject.toml, and keep an
# image's that does, as the rest of an image's libraries are kept. 0.5.1 is the FlyDSL stack.json's aiter pins,
# and the one the kernels are evaluated on where an image's is older (SGLang 1.0.0's is 0.4.2); a floor alone
# would let pip take the newest release, on which no kernel is evaluated. vLLM 0.35.0's 0.5.3 is kept.
# Run it from the repository's root, after AKLR's install with --no-deps, or before one with its dependencies.
#
#   bash scripts/install_flydsl.sh
set -euo pipefail

flydsl=0.5.1
if python3 - "$flydsl" <<'PY'; then
import sys
import tomllib
from importlib.metadata import PackageNotFoundError, version

from packaging.requirements import Requirement

with open("pyproject.toml", "rb") as file:
    dependencies = [Requirement(line) for line in tomllib.load(file)["project"]["dependencies"]]
requirement = next(dependency for dependency in dependencies if dependency.name == "flydsl")
assert requirement.specifier.contains(sys.argv[1]), f"FlyDSL {sys.argv[1]} does not meet {requirement}"
try:
    installed = version("flydsl")
except PackageNotFoundError:
    installed = None
print(f"FlyDSL {installed} is installed; AKLR requires {requirement}")
sys.exit(0 if installed is not None and requirement.specifier.contains(installed, prereleases=True) else 1)
PY
  echo "Kept"
else
  python3 -m pip install "flydsl==$flydsl"
fi
