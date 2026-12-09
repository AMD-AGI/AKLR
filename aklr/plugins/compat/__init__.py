# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The compatibility patches of the sglang and vllm plugins (``aklr/core/compat.py``), one module per
package they fix. ``apply`` is the plugins' entry: it declares every patch here, then applies the ones
due in the calling framework's process; with AKLR off, ``reject_unpatched`` ends a process that would
need one."""

from __future__ import annotations

from aklr.core.compat import REGISTRY
from aklr.plugins.compat import aiter, sglang  # noqa: F401 (declares their patches)

__all__ = ["apply", "reject_unpatched"]


def apply(framework: str) -> None:
    """Apply the patches due in this ``framework`` process (``PatchRegistry.apply``)."""
    REGISTRY.apply(framework)


def reject_unpatched(framework: str) -> None:
    """With AKLR off, which applies no patch: raise if a patch is due in this ``framework`` process. Such a stack
    computes wrong or faults without its fixes, so it is no stock baseline; ``AKLR_COMPAT_PATCHES=none`` runs
    it unfixed all the same."""
    if due := REGISTRY.due(framework):
        raise RuntimeError(
            f"AKLR is off, and this {framework} stack needs the compatibility patches "
            f"{', '.join(patch.id for patch in due)}, which apply only with AKLR on: run the AKLR-off baseline "
            "on a stack that needs none, or set AKLR_COMPAT_PATCHES=none to run it without them"
        )
