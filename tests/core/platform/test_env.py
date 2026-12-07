# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest

from aklr.core.platform import env
from aklr.core.platform.env import DEFAULT_MIN_SPEEDUP, DEFAULT_SOFT_MIN_SPEEDUP


class TestValues:
    """``env.AKLR_*``: each declared variable parsed; a bad value is a ``ValueError`` naming it."""

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("AKLR_EXPORT", "2"),
            ("AKLR_MIN_SPEEDUP", "abc"),
            ("AKLR_MIN_SPEEDUP", "nan"),
            ("AKLR_SOFT_MIN_SPEEDUP", "abc"),
            ("AKLR_SOFT_MIN_SPEEDUP", "nan"),
            ("AKLR_SOFT_MIN_SPEEDUP", "1.06"),
            ("AKLR_SGLANG_PLUGIN", "true"),
            ("AKLR_AITER_PLUGIN", "yes"),
            ("AKLR_TRACE", "1"),
            ("AKLR_DSV4_SPARSE_DECODE", "on"),
            ("AKLR_DSV4_MOE_EXPERTS", "off"),
            ("AKLR_SGLANG_DSPARK_STEP_LOGITS", "2"),
        ],
    )
    def test_bad_value_raises(self, monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
        """Reading the variable raises ``ValueError`` naming it."""
        monkeypatch.setenv(name, value)
        with pytest.raises(ValueError, match=name):
            getattr(env, name)

    @pytest.mark.parametrize(
        ("name", "value", "expected"),
        [
            ("AKLR_DISABLE", "", "0"),
            ("AKLR_DISABLE", "gemm@1.0", "gemm@1.0"),
            ("AKLR_EXPORT", "1", True),
            ("AKLR_EXPORT", "", False),
            ("AKLR_MIN_SPEEDUP", "0.5", 0.5),
            ("AKLR_MIN_SPEEDUP", "", DEFAULT_MIN_SPEEDUP),
            ("AKLR_SOFT_MIN_SPEEDUP", "", DEFAULT_SOFT_MIN_SPEEDUP),
            ("AKLR_SOFT_MIN_SPEEDUP", "1.01", 1.01),
            ("AKLR_AITER_PLUGIN", "capture", "capture"),
            ("AKLR_TRACE", "", ""),
            ("AKLR_TRACE", "op", "op"),
            ("AKLR_MEASURED_DIR", "", None),
            ("AKLR_DSV4_SPARSE_DECODE", "", "1"),
            ("AKLR_DSV4_SPARSE_DECODE", "bitwise", "bitwise"),
            ("AKLR_DSV4_SORT_QUANT", "", True),
            ("AKLR_DSV4_MOE_EXPERTS", "0", False),
            ("AKLR_SGLANG_DSV41_GLUE", "", True),
            ("AKLR_SGLANG_DSV41_DSPARK_FOLDS", "0", False),
            ("AKLR_SGLANG_DSPARK_VERIFY_LOGITS", "", True),
            ("AKLR_SGLANG_DSPARK_STEP_LOGITS", "1", True),
        ],
    )
    def test_parses_the_value(self, monkeypatch: pytest.MonkeyPatch, name: str, value: str, expected) -> None:
        """The attribute is the parsed value; empty reads as the default."""
        monkeypatch.setenv(name, value)
        assert getattr(env, name) == expected

    def test_a_path_is_absolute(self, monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
        """A relative ``AKLR_EXPORT_DIR`` reads against the working directory."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("AKLR_EXPORT_DIR", "out")
        assert env.AKLR_EXPORT_DIR == tmp_path / "out"

    @pytest.mark.parametrize(
        ("variables", "expected"),
        [
            ({"AKLR_KERNEL_CACHE_DIR": "cache", "XDG_CACHE_HOME": "/xdg"}, "{cwd}/cache"),
            ({"XDG_CACHE_HOME": "/xdg", "HOME": "/home"}, "/xdg/aklr/kernels"),
            ({"HOME": "/home"}, "/home/.cache/aklr/kernels"),
            ({}, None),
        ],
        ids=["own", "xdg", "home", "none"],
    )
    def test_the_kernel_cache_falls_back_to_the_user_cache(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path, variables: dict[str, str], expected: str | None
    ) -> None:
        """``AKLR_KERNEL_CACHE_DIR``, else ``$XDG_CACHE_HOME/aklr/kernels``, else ``$HOME/.cache/aklr/kernels``."""
        monkeypatch.chdir(tmp_path)
        for name in ("AKLR_KERNEL_CACHE_DIR", "XDG_CACHE_HOME", "HOME"):
            monkeypatch.delenv(name, raising=False)
        for name, value in variables.items():
            monkeypatch.setenv(name, value)
        cache = env.AKLR_KERNEL_CACHE_DIR
        assert (str(cache) if cache else None) == (expected.format(cwd=tmp_path) if expected else None)

    @pytest.mark.parametrize(
        ("value", "all_disabled", "contracts"),
        [
            ("", False, set()),
            ("1", True, set()),
            ("gemm@1.0, bmm@1.0", False, {"gemm@1.0", "bmm@1.0"}),
        ],
    )
    def test_disable_names_contracts(
        self, monkeypatch: pytest.MonkeyPatch, value: str, all_disabled: bool, contracts: set[str]
    ) -> None:
        """``AKLR_DISABLE=1`` disables all; a list of contract ids disables those, not all."""
        monkeypatch.setenv("AKLR_DISABLE", value)
        assert (env.all_disabled(), env.disabled_contracts()) == (all_disabled, contracts)


class TestCache:
    """Each variable parsed at its first read and cached from then on."""

    def test_the_first_read_is_cached(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A change after the first read is not seen until ``reset_cache``."""
        assert env.AKLR_EXPORT is False
        monkeypatch.setenv("AKLR_EXPORT", "1")
        assert env.AKLR_EXPORT is False
        env.reset_cache("AKLR_EXPORT")
        assert env.AKLR_EXPORT is True

    def test_set_env_drops_the_cached_value(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``set_env`` writes the environment and the next read parses it; ``None`` unsets it."""
        monkeypatch.setenv("AKLR_EXPORT", "0")
        assert env.AKLR_EXPORT is False
        env.set_env("AKLR_EXPORT", "1")
        assert (env.AKLR_EXPORT, env.is_set("AKLR_EXPORT")) == (True, True)
        env.set_env("AKLR_EXPORT", None)
        assert (env.AKLR_EXPORT, env.is_set("AKLR_EXPORT")) == (False, False)

    def test_a_disabled_cache_reads_every_time(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """After ``disable_envs_cache`` every read parses the environment, until ``enable_envs_cache``."""
        env.disable_envs_cache()
        try:
            assert env.AKLR_EXPORT is False
            monkeypatch.setenv("AKLR_EXPORT", "1")
            assert env.AKLR_EXPORT is True
        finally:
            env.enable_envs_cache()

    @pytest.mark.parametrize(
        "call",
        [env.is_set, env.reset_cache, lambda name: env.set_env(name, "1"), lambda name: getattr(env, name)],
        ids=["is_set", "reset_cache", "set_env", "getattr"],
    )
    def test_an_undeclared_name_raises(self, call) -> None:
        """A name ``environment_variables`` does not declare is an ``AttributeError``."""
        with pytest.raises(AttributeError, match="AKLR_UNKNOWN"):
            call("AKLR_UNKNOWN")

    def test_every_declared_variable_is_listed(self) -> None:
        """``dir(env)`` lists every declared variable."""
        assert set(env.environment_variables) <= set(dir(env))
