# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Every SGLang name the V4-Pro glue relies on (each module's ``SGLANG_READS``) is in the installed SGLang."""

import ast
import importlib.util
from pathlib import Path

import pytest

import aklr


def test_every_name_the_glue_reads_is_in_the_installed_sglang():
    reads = []
    package = Path(aklr.__file__).parent / "plugins/sglang/monokernels/deepseek_v4_pro"
    for path in sorted(package.rglob("*.py")):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.Assign) and any(
                getattr(t, "id", None) == "SGLANG_READS" for t in node.targets
            ):
                reads += [
                    (file, name) for file, names in ast.literal_eval(node.value).items() for name in names
                ]
    assert reads
    spec = importlib.util.find_spec("sglang")
    if spec is None:
        pytest.skip("sglang is not installed")
    root = Path(spec.origin).parent
    missing = [
        (file, name)
        for file, name in reads
        if not (root / file).is_file() or name.split("(")[0] not in (root / file).read_text()
    ]
    assert missing == []
