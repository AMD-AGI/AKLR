# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Triton file cache, usable from another directory than the one it was written in."""

from __future__ import annotations

import json

from triton.runtime.cache import FileCacheManager

__all__ = ["RelocatableCache"]


class RelocatableCache(FileCacheManager):
    """Set as ``TRITON_CACHE_MANAGER``. Triton's own records a kernel's files by absolute path; they lie in
    the directory that records them."""

    def get_group(self, filename: str) -> dict[str, str] | None:
        """The files put under ``filename``, by name; ``None`` unless all are here."""
        group = self.get_file(f"__grp__{filename}")
        if group is None:
            return None
        with open(group) as file:
            names = json.load(file)["child_paths"]
        return {name: self._make_path(name) for name in names} if all(map(self.has_file, names)) else None
