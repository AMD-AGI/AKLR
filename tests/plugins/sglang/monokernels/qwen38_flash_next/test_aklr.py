# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""AKLR's changes to the vendored Qwen3.8-Flash-Next monokernel (``VENDORED.md``): concurrency 1 and 2 only,
the GDN and PLE states read from SGLang 0.5.23's request pool, and every SGLang name the package reads present in
the installed SGLang."""

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

import aklr
from aklr.plugins.sglang import monokernels
from aklr.plugins.sglang.monokernels.qwen38_flash_next import spec as q38
from aklr.plugins.sglang.monokernels.qwen38_flash_next.gfx950 import config
from aklr.plugins.sglang.monokernels.qwen38_flash_next.gfx950 import runner as R

PACKAGE = Path(aklr.__file__).parent / "plugins/sglang/monokernels/qwen38_flash_next"


def test_the_launches_take_one_or_two_requests():
    assert (q38.MAX_R, config.MAX_R, config.MAX_T) == (2, 2, 8)
    assert q38.WIDTHS == (4, 8)


def test_the_target_and_the_draft_are_registered_on_0_5_23():
    for arch, module in (("Qwen4ExpForConditionalGeneration", "spec"), ("Qwen4ExpForCausalLMMTP", "draft")):
        path, versions = monokernels.SPECS[arch]
        assert path == f"aklr.plugins.sglang.monokernels.qwen38_flash_next.{module}:SPEC"
        assert versions == ("0.5.23",)


def test_the_states_come_from_the_request_pool_without_a_layer_router(monkeypatch):
    """SGLang 0.5.23's KV pool has no layer_router: the GDN and PLE states are the request pool's, by layer id."""
    asked = []
    rtp = SimpleNamespace(
        mamba2_layer_cache=lambda layer_id: asked.append(("gdn", layer_id)) or "gdn cache",
        short_conv_layer_cache=lambda layer_id: asked.append(("ple", layer_id)) or "ple state",
        short_conv_layer_intermediate_cache=lambda layer_id: (
            asked.append(("iple", layer_id)) or "ple scratch"
        ),
    )
    from sglang.srt.model_executor import forward_context

    monkeypatch.setattr(forward_context, "get_req_to_token_pool", lambda: rtp)
    kvp = SimpleNamespace()
    assert R.gdn_cache(kvp, 4) == "gdn cache"
    assert R.ple_states(kvp, 1) == ("ple state", "ple scratch")
    assert asked == [("gdn", 4), ("ple", 1), ("iple", 1)]


def test_a_kv_pool_with_a_layer_router_is_read_through_it():
    """SGLang 1.0 (upstream's): the layer router of the KV pool."""
    view = SimpleNamespace(
        mamba2_layer_cache=lambda i: ("gdn", i),
        layer_cache=lambda i: ("ple", i),
        layer_intermediate_cache=lambda i: ("iple", i),
    )
    kvp = SimpleNamespace(
        layer_router=SimpleNamespace(
            read=lambda layer_id, part: SimpleNamespace(view=view, view_layer_id=layer_id + 100)
        )
    )
    assert R.gdn_cache(kvp, 4) == ("gdn", 104)
    assert R.ple_states(kvp, 1) == (("ple", 101), ("iple", 101))


def _reads():
    for path in sorted(PACKAGE.rglob("*.py")):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.Assign) and any(
                getattr(t, "id", None) == "SGLANG_READS" for t in node.targets
            ):
                for pattern, names in ast.literal_eval(node.value).items():
                    yield path.relative_to(PACKAGE), pattern, names


def test_every_name_the_package_reads_is_in_the_installed_sglang():
    """Each module's ``SGLANG_READS``: a file is named by its locations newest first (``new.py|old.py``), and
    the first the installed SGLang has must hold every name (a parameter ``f(p)`` as its function's name)."""
    reads = list(_reads())
    assert reads
    spec = importlib.util.find_spec("sglang")
    if spec is None:
        pytest.skip("sglang is not installed")
    root = Path(spec.origin).parent
    missing = []
    for module, pattern, names in reads:
        files = next((found for alt in pattern.split("|") if (found := sorted(root.glob(alt)))), [])
        text = "".join(f.read_text() for f in files)
        missing += [(str(module), pattern, n) for n in names if not files or n.split("(")[0] not in text]
    assert missing == []
