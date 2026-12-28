#!/bin/bash
# Install AMD's TraceLens for the skill, as TraceLens/ and the virtual environment venv/ in the current directory.
# usage: install_tracelens.sh <commit>
set -euo pipefail

skill=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
git clone --quiet https://github.com/AMD-AGI/TraceLens TraceLens
git -C TraceLens checkout --quiet --detach "$1"
# TraceLens has no specification of this GPU, which its skill needs by name.
cp "$skill/mi355x.json" TraceLens/TraceLens/Agent/Analysis/utils/arch/MI355X.json
python3 -m venv venv
venv/bin/pip install --quiet ./TraceLens
