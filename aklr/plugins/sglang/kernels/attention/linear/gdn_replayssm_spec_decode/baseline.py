# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Callable
from typing import Any

from aklr.core.operator import Baseline
from aklr.core.operator.baseline import Performance

CURSORS = ("write_pos", "cache_base", "is_flush")


class CommitGdnReplayssmCircularBaseline(Baseline):
    """sglang's commit_gdn_replayssm_circular."""

    def run(self, **inputs: Any) -> None:
        # on use: AKLR also loads without sglang
        from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import (
            commit_gdn_replayssm_circular,
        )

        commit_gdn_replayssm_circular(**inputs)

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """fn(**inputs) timed as Baseline.profile times it, but every call from the cursors given: a call
        resets those of the rings it folds, and a call after it on the same rings would fold none.
        """
        given = {name: inputs[name].clone() for name in CURSORS}

        def from_the_cursors_given(**its: Any) -> None:
            for name, cursor in given.items():
                its[name].copy_(cursor)
            fn(**its)

        return super().profile(from_the_cursors_given, inputs)
