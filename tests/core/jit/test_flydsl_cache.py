# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Which FlyDSL needs the launch cache aklr.core.jit.flydsl_cache puts back for AKLR's FlyDSL kernels."""

import pytest

flydsl = pytest.importorskip("flydsl")

from aklr.core.jit import flydsl_cache  # noqa: E402


@pytest.mark.parametrize(("version", "needed"), [("0.4.2", False), ("0.5.0", True), ("0.5.1.dev3", True)])
def test_only_a_flydsl_that_traces_every_call_needs_it(monkeypatch, version, needed):
    monkeypatch.setattr(flydsl, "__version__", version)
    assert flydsl_cache.is_needed() is needed
