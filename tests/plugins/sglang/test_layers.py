# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The sglang plugin's layers: a made-up class under sglang.srt.layers with a subclass in its place, and what
is checked before a subclass is registered. Run where sglang is installed.
"""

import sys
import types

import pytest
import torch

from aklr.plugins.sglang import layers
from aklr.plugins.sglang.layers import SglLayer, sgl_layer

hook_registry = pytest.importorskip("sglang.srt.plugins.hook_registry")

MADE_UP = "sglang.srt.layers.made_up"
SCALE = f"{MADE_UP}.Scale"
# sglang's side: a layer with a setting, whose forward calls a private method of its own, a class derived
# from it, and a private class
SGLANG = """
import torch


class Scale(torch.nn.Module):
    limit = 10

    def forward(self, x, factor=2.0):
        return self._scaled(x, factor)

    def _scaled(self, x, factor):
        return x * factor


class Derived(Scale):
    pass


class _Hidden(torch.nn.Module):
    def forward(self, x):
        return x
"""


def forward(self, x, factor=2.0):
    """A forward of Scale's parameters that subtracts, so that what ran shows."""
    return x - factor


def subclass(*bases: type, **methods) -> type:
    """A class named Ours of these bases that defines these methods."""
    return type("Ours", bases, methods)


@pytest.fixture
def made_up(monkeypatch):
    """The module sglang.srt.layers.made_up, of the source above."""
    import sglang.srt.layers

    module = types.ModuleType(MADE_UP)
    exec(SGLANG, module.__dict__)
    monkeypatch.setitem(sys.modules, MADE_UP, module)
    monkeypatch.setattr(sglang.srt.layers, "made_up", module, raising=False)
    return module


@pytest.fixture
def model(made_up, monkeypatch):
    """A module of sglang's that imported Scale by name, as a model's file does."""
    module = types.ModuleType("sglang.srt.models.made_up")
    module.Scale = made_up.Scale
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


def register(monkeypatch, *declared: SglLayer) -> None:
    """What sglang does at its start with the plugin, these the layers declared: registered, then applied."""
    monkeypatch.setattr(layers, "declared", lambda: list(declared))
    layers.register()
    hook_registry.HookRegistry.apply_hooks()


def test_sglang_builds_the_subclass_where_it_builds_the_layer(made_up, model, monkeypatch, logged):
    ours = subclass(made_up.Scale, forward=forward)
    register(monkeypatch, SglLayer(target=SCALE, cls=ours, version=">=0"))
    assert made_up.Scale is ours and model.Scale is ours
    x = torch.ones(3)
    assert torch.equal(model.Scale()(x), x - 2.0)
    assert logged == [f"{__name__}:Ours serves {SCALE}"]


def test_a_subclass_may_override_a_private_method_and_the_rest_is_sglangs(made_up, monkeypatch):
    ours = subclass(made_up.Scale, _scaled=lambda self, x, factor: x * 7)
    register(monkeypatch, SglLayer(target=SCALE, cls=ours, version=">=0"))
    x = torch.ones(3)
    assert torch.equal(made_up.Scale()(x), x * 7)  # sglang's forward, which calls _scaled


def test_a_class_sglang_derived_from_the_layer_before_stays_sglangs(made_up, monkeypatch):
    ours = subclass(made_up.Scale, forward=forward)
    register(monkeypatch, SglLayer(target=SCALE, cls=ours, version=">=0"))
    x = torch.ones(3)
    assert not issubclass(made_up.Derived, ours)
    assert torch.equal(made_up.Derived()(x), x * 2.0)


@pytest.mark.parametrize("off", ["AKLR_PLUGIN", "AKLR_PLUGIN_SGLANG", "version"])
def test_switched_off_or_for_another_sglang_the_layer_is_sglangs(made_up, monkeypatch, logged, off):
    theirs = made_up.Scale
    if off != "version":
        monkeypatch.setenv(off, "0")
    version = "==0.0.1" if off == "version" else ">=0"
    register(monkeypatch, SglLayer(target=SCALE, cls=subclass(theirs, forward=forward), version=version))
    assert made_up.Scale is theirs
    assert len(logged) == (off == "version") and all("is not ==0.0.1" in line for line in logged)


@pytest.mark.parametrize(
    ("target", "cls", "error"),
    [
        # not under sglang.srt.layers
        ("sglang.srt.models.made_up.Scale", lambda m: subclass(m.Scale, forward=forward), "not a public"),
        # private
        (f"{MADE_UP}._Hidden", lambda m: subclass(m._Hidden, forward=lambda self, x: x), "not a public"),
        # sets an attribute of sglang's class
        (SCALE, lambda m: subclass(m.Scale, forward=forward, limit=3), "sets limit"),
        # what every plugin's module checks alike (tests/plugins/test_declare.py): no subclass of the target,
        # a method of other parameters than sglang's
        (SCALE, lambda m: subclass(torch.nn.Module, forward=forward), "is not a subclass"),
        (SCALE, lambda m: subclass(m.Scale, forward=lambda self, x: x), "forward takes"),
    ],
)
def test_a_subclass_that_may_not_take_the_layers_place_is_refused(made_up, monkeypatch, target, cls, error):
    theirs = made_up.Scale
    with pytest.raises(ValueError, match=error):
        register(monkeypatch, SglLayer(target=target, cls=cls(made_up), version=">=0"))
    assert made_up.Scale is theirs


def test_a_subclass_may_set_a_name_of_its_own(made_up, monkeypatch):
    ours = subclass(made_up.Scale, forward=forward, BLOCK=512)
    register(monkeypatch, SglLayer(target=SCALE, cls=ours, version=">=0"))
    assert made_up.Scale is ours


def test_a_subclass_that_sets_the_order_a_fused_op_picks_its_backend_in_is_refused(monkeypatch):
    from sglang.srt.layers.activation import SiluAndMul

    ours = subclass(SiluAndMul, forward_cuda=lambda self, x: x, priority=())
    declared = SglLayer(target="sglang.srt.layers.activation.SiluAndMul", cls=ours, version=">=0")
    with pytest.raises(ValueError, match="sets priority"):
        register(monkeypatch, declared)


@pytest.mark.parametrize(
    "defined",
    [
        {"forward": lambda self, *args, backend=None, **kwargs: None},
        {"forward_cuda": lambda self, x: x},
        {"forward_aiter": lambda self, x, limit=0.0: x},
        {"forward_native": lambda self, x: x},
    ],
)
def test_which_method_of_a_fused_op_a_subclass_overrides_is_its_own_choice(defined):
    from sglang.srt.layers.activation import SiluAndMul

    ours = subclass(SiluAndMul, **defined)
    # checked, not registered: sglang's own class stays in its place for the other tests
    layers._check(SglLayer(target="sglang.srt.layers.activation.SiluAndMul", cls=ours, version=">=0"))


def test_a_layer_two_subclasses_name_is_refused(made_up, monkeypatch):
    theirs = made_up.Scale
    declared = [
        SglLayer(target=SCALE, cls=subclass(theirs, forward=forward), version=">=0") for _ in range(2)
    ]
    with pytest.raises(ValueError, match="is named by"):
        register(monkeypatch, *declared)
    assert made_up.Scale is theirs


def test_the_decorator_declares_the_class_and_leaves_it_as_it_is(made_up, monkeypatch):
    # a copy, of the plugin's own, which are imported for it: what is declared here is gone after the test
    monkeypatch.setattr(layers, "_declared", layers.declared())
    ours = subclass(made_up.Scale, forward=forward)
    attributes = dict(vars(ours))
    assert sgl_layer(target=SCALE, version=">=0")(ours) is ours
    assert dict(vars(ours)) == attributes
    declared = SglLayer(target=SCALE, cls=ours, version=">=0")
    assert layers._declared[-1] == declared
    # the class is not defined under aklr/plugins/sglang/layers
    assert declared not in layers.declared()
