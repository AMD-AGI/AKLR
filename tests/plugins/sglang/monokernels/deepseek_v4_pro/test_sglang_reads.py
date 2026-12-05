# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4-Pro's glue follows SGLang's own functions: each module lists what it reads of SGLang in
``SGLANG_READS``, and a new SGLang image needs every name still there."""

import ast
import importlib.util
from pathlib import Path

import pytest

import aklr

_PACKAGE = Path(aklr.__file__).parent / "plugins" / "sglang" / "monokernels" / "deepseek_v4_pro"


def _reads() -> list[tuple[str, str, str]]:
    """(module file, file under sglang/, name) for every SGLANG_READS entry of the package's modules, read
    from their source (importing them needs SGLang)."""
    out = []
    for path in sorted(_PACKAGE.rglob("*.py")):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "SGLANG_READS" for t in node.targets
            ):
                for file, names in ast.literal_eval(node.value).items():
                    out += [(path.name, file, name) for name in names]
    return out


def test_the_glue_says_what_it_reads_of_sglang():
    assert _reads()


def test_every_name_the_glue_reads_is_in_the_installed_sglang():
    spec = importlib.util.find_spec("sglang")
    if spec is None:
        pytest.skip("sglang is not installed")
    root = Path(spec.origin).parent
    missing = [
        (module, file, name)
        for module, file, name in _reads()
        if not (root / file).is_file() or name.split("(")[0] not in (root / file).read_text()
    ]
    assert missing == []
