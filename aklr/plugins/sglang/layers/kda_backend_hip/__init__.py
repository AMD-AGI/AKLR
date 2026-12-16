# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The KDA chain verify in ReplaySSM ring mode (Kimi-K3's) and in per-step snapshot mode, as sglang runs them on
gfx950."""

from aklr.plugins.sglang.layers.kda_backend_hip.api import kda_chain_verify_ring, kda_chain_verify_snapshots

__all__ = ["kda_chain_verify_ring", "kda_chain_verify_snapshots"]
