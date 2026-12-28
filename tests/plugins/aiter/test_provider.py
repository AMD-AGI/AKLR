# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The aiter plugin's provider: an operator declared for one of aiter's ops serves it, and its inputs are
to be the function's parameters. Run where an aiter with plugins is installed.
"""

import importlib
import inspect
from types import SimpleNamespace

import pytest

import aklr.plugins.aiter as aiter_plugin
from aklr.plugins.aiter import AiterOp, aiter_op, enable_aiter_provider

plugin = pytest.importorskip("aiter.plugin")
provider = importlib.import_module("aklr.plugins.aiter.provider")  # after the skip: it imports aiter


@pytest.fixture
def made_up(monkeypatch):
    """Has aiter route an op made_up, of a function with these parameters."""

    def route(function=lambda a, b, negate=False: None) -> None:
        routed = SimpleNamespace(contract=inspect.signature(function))
        monkeypatch.setitem(plugin._routed_ops, "made_up", routed)

    return route


def declare(monkeypatch, *ops: AiterOp) -> None:
    """These as the ops the plugin's directories declare."""
    monkeypatch.setattr(provider, "declared", lambda: list(ops))


@pytest.mark.parametrize(
    ("function", "served"),
    [
        (lambda a, b, negate=False: None, True),
        (lambda a, b: None, False),  # negate is missing
        (lambda b, a, negate=False: None, False),  # another order
    ],
)
def test_an_operator_whose_inputs_are_not_the_functions_parameters_raises(
    operator, monkeypatch, made_up, function, served
):
    made_up(function)
    declare(
        monkeypatch,
        AiterOp(target="made_up", op_version=1, operator=operator, version=">=0", path="aiter/made_up.py"),
    )
    if served:
        assert provider.Provider().operators == {("made_up", 1): operator}
        return
    with pytest.raises(ValueError, match=r"takes .* aiter's made_up takes"):
        provider.Provider()
    with pytest.raises(ValueError, match="aiter's made_up takes"):  # an engine's plugin does not start
        enable_aiter_provider("a test")


def test_an_operator_serves_its_op_at_the_version_declared_and_not_by_its_name(
    operator, monkeypatch, made_up, logged
):
    made_up()
    assert "made_up" not in operator.name
    declare(
        monkeypatch,
        AiterOp(target="made_up", op_version=3, operator=operator, version=">=0", path="aiter/made_up.py"),
    )
    served = provider.Provider()
    assert served.operators == {("made_up", 3): operator}
    assert served.op_versions == {"made_up": {3}}
    assert logged == [f"{operator.name} serves aiter's made_up, version 3"]


def test_a_module_of_aiters_that_needs_a_gpu_to_import_does_not_stop_the_plugin(
    operator, monkeypatch, made_up, tmp_path
):
    made_up()
    (tmp_path / "needs_a_gpu.py").write_text("raise RuntimeError('0 active drivers')\n")
    monkeypatch.syspath_prepend(tmp_path)
    declare(
        monkeypatch,
        AiterOp(target="made_up", op_version=1, operator=operator, version=">=0", path="needs_a_gpu.py"),
    )
    assert provider.Provider().operators == {("made_up", 1): operator}


@pytest.mark.parametrize("off", ["version", "requires"])
def test_an_operator_for_another_aiter_is_left_out(operator, monkeypatch, made_up, logged, off):
    made_up()
    if off == "requires":
        operator.requires = {"aiter": "==0.0.1"}
    version = "==0.0.1" if off == "version" else ">=0"
    declare(
        monkeypatch,
        AiterOp(target="made_up", op_version=1, operator=operator, version=version, path="aiter/made_up.py"),
    )
    assert provider.Provider().operators == {}
    (line,) = logged
    assert line.startswith(f"{operator.name} is not served: aiter ") and line.endswith("is not ==0.0.1")


def test_an_op_two_operators_name_at_one_version_is_refused(operator, monkeypatch, made_up):
    made_up()
    op = AiterOp(target="made_up", op_version=1, operator=operator, version=">=0", path="aiter/made_up.py")
    declare(monkeypatch, op, op)
    with pytest.raises(ValueError, match="is named by two operators"):
        provider.Provider()


def test_the_decorator_declares_the_operator_and_leaves_it_as_it_is(operator, monkeypatch):
    # a copy, of the plugin's own: what is declared here is gone after the test
    monkeypatch.setattr(aiter_plugin, "_declared", aiter_plugin.declared())
    attributes = dict(vars(operator))
    assert (
        aiter_op(target="made_up", op_version=1, version=">=0", path="aiter/made_up.py")(operator) is operator
    )
    assert dict(vars(operator)) == attributes
    declared = AiterOp(
        target="made_up", op_version=1, operator=operator, version=">=0", path="aiter/made_up.py"
    )
    assert aiter_plugin._declared[-1] == declared
    # the operator is not defined under aklr/plugins/aiter
    assert declared not in aiter_plugin.declared()
