# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest

from aklr.core.platform.env import (
    DEFAULT_MIN_SPEEDUP,
    DEFAULT_SOFT_MIN_SPEEDUP,
    ENV_DISABLE,
    ENV_SOFT_MIN_SPEEDUP,
    RuntimeEnv,
)


class TestRuntimeEnv:
    """The ``AKLR_*`` variables parsed; a bad value is a ``ValueError``."""

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("AKLR_EXPORT", "2"),
            ("AKLR_MIN_SPEEDUP", "abc"),
            ("AKLR_MIN_SPEEDUP", "nan"),
            ("AKLR_SOFT_MIN_SPEEDUP", "abc"),
            ("AKLR_SOFT_MIN_SPEEDUP", "nan"),
            ("AKLR_SOFT_MIN_SPEEDUP", "1.06"),
        ],
    )
    def test_bad_value_raises(self, monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
        """``RuntimeEnv()`` raises ``ValueError`` naming the variable."""
        monkeypatch.setenv(name, value)
        with pytest.raises(ValueError, match=name):
            RuntimeEnv()

    def test_the_soft_minimum_speedup_is_three_percent_unless_set(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``AKLR_SOFT_MIN_SPEEDUP`` is validation's Soft Entry, at most its Hard Entry."""
        assert (DEFAULT_SOFT_MIN_SPEEDUP, DEFAULT_MIN_SPEEDUP) == (1.03, 1.05)
        assert RuntimeEnv().soft_min_speedup == 1.03
        monkeypatch.setenv(ENV_SOFT_MIN_SPEEDUP, "1.01")
        assert RuntimeEnv().soft_min_speedup == 1.01

    def test_disable_names_contracts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``AKLR_DISABLE=gemm@1.0,bmm@1.0`` disables those two contracts, not all."""
        monkeypatch.setenv(ENV_DISABLE, "gemm@1.0,bmm@1.0")
        env = RuntimeEnv()
        assert env.disabled_contracts == {"gemm@1.0", "bmm@1.0"}
        assert not env.is_all_disabled
