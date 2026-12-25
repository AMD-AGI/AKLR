# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's DSA front on vLLM: what a CPU can check of the kernel sources its schemas commit. The kernel itself runs
on a GPU only."""

import json
import re

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.plugins.vllm.models.kimi_k3.dsa_front.contract import KIMI_K3_DSA_FRONT


def test_every_row_the_front_admits_keeps_its_norm_reciprocals_inside_the_shared_buffer():
    """The q and kv norms each keep a reciprocal a row at ``red + (base - back + row)`` in the shared buffer ``red``:
    for every row the kernel admits (``MAX_S``) those words lie inside the buffer. With the q norm's eight words from
    the end, a step of 9 rows or more wrote past it."""
    paths = committed_schema_paths(op_dir(KIMI_K3_DSA_FRONT.op_package))
    assert paths
    for path in paths:
        sources = {s["path"]: s["content"] for s in json.loads(path.read_text())["kernel"]["sources"]}
        mla = sources["mla.py"]
        rows = int(re.search(r"^\s*MAX_S = (\d+)", mla, re.M)[1])
        # the buffer is the larger of this and the waves' words: at least this many
        words = int(re.search(r"red: fx\.Array\[fx\.Float32, max\(WAVES \* 64 \* 4, (\d+)\)", mla)[1])
        slots = re.findall(r"red \+ \((\d+) - (\d+) \+ (?:tid|t)\)", mla)
        assert len(slots) == 4, path  # each norm writes its reciprocals and reads them back
        for base, back in slots:
            assert int(base) - int(back) + rows <= words, (path.name, base, back)
