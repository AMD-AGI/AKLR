# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The compatibility patches of the sglang and vllm plugins (``aklr/core/compat.py``), one module per
package they fix. ``apply`` is the plugins' entry: it declares every patch here, then applies the ones
due in the calling framework's process, with AKLR on or off."""

from __future__ import annotations

from aklr.core.compat import REGISTRY
from aklr.plugins.compat import aiter, sglang  # noqa: F401 (declares their patches)

__all__ = ["apply"]


def apply(framework: str) -> None:
    """Apply the patches due in this ``framework`` process (``PatchRegistry.apply``)."""
    REGISTRY.apply(framework)
