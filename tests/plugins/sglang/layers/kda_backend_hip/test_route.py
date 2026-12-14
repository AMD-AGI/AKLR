# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The route of sglang's gfx950 chain verify (kda_verify_gfx950) to kda_chain_verify_ring: the sglang versions it
is installed on."""

import pytest

from aklr.plugins.sglang import hook

TARGET = "sglang.kernels.ops.attention.linear.kda_verify_gfx950.kda_verify_gfx950"
(DECLARED,) = (declared for declared in hook.routes() if declared.target == TARGET)


# 0.5.24.dev809 is Kimi-K3.1's model image; 1.0.0 the release, whose kda_verify_gfx950 takes the same parameters
# (GLM-5.3-Flash's KDA layers under --enable-linear-replayssm-spec)
@pytest.mark.parametrize("installed", ["0.5.24.dev809", "1.0.0"])
def test_the_route_is_installed_on(installed):
    assert hook.sglang_version_matches(installed, DECLARED.versions)


@pytest.mark.parametrize("installed", ["0.5.23", "0.5.24", "1.0.1"])
def test_the_route_is_not_installed_on(installed):
    assert not hook.sglang_version_matches(installed, DECLARED.versions)
