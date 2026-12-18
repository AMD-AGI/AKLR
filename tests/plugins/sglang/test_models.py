# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The sglang plugin's models: an architecture of sglang's found to be the class declared for it, and what
is checked before a class is registered, on classes made up for the test. No model is built here: a server
is what builds one. Run where sglang is installed.
"""

import importlib
import itertools

import pytest
import torch

from aklr.plugins.sglang import models
from aklr.plugins.sglang.models import SglModel

registry = pytest.importorskip("sglang.srt.models.registry")

GLM, DEEPSEEK = "GlmMoeDsaForCausalLM", "DeepseekV3ForCausalLM"  # two architectures sglang has a model of
SUBCLASS = "from sglang.srt.models import {module}\n\n\nclass {name}({module}.{of}):\n    pass\n"
numbers = itertools.count()


@pytest.fixture(autouse=True)
def sglang_as_it_was():
    """After the test sglang's registry holds what it held before it: what a test registers is gone. So is
    what a test declares; what the plugin's own directories declare stays, as they are imported once.
    """
    architectures, declared = dict(registry.ModelRegistry.models), list(models._declared)
    yield
    registry.ModelRegistry.models.clear()
    registry.ModelRegistry.models.update(architectures)
    models._declared[:] = [
        one
        for one in models._declared
        if one in declared or one.cls.__module__.startswith("aklr.plugins.sglang.")
    ]


@pytest.fixture
def made(tmp_path, monkeypatch):
    """Makes a directory of a model, of the test's own, its model.py of the source given with the class
    named its EntryClass, and gives the class. Each has a name of its own, as sglang remembers the classes
    it found in one.
    """
    monkeypatch.syspath_prepend(tmp_path)

    def make(source: str, name: str) -> type:
        package = f"aklr_test_models_{next(numbers)}"
        (tmp_path / package).mkdir()
        (tmp_path / package / "__init__.py").write_text("")
        (tmp_path / package / "model.py").write_text(f"{source}\n\nEntryClass = {name}\n")
        importlib.invalidate_caches()  # the directory is new since its parent was last looked into
        return getattr(importlib.import_module(f"{package}.model"), name)

    return make


@pytest.fixture
def glm(made):
    """A declaration of a subclass of sglang's class for GLM's architecture, made up for the test."""
    cls = made(SUBCLASS.format(module="glm4_moe", name=GLM, of=GLM), GLM)
    return SglModel(architecture=GLM, cls=cls, version=">=0")


def declare(monkeypatch, *declared: SglModel) -> None:
    """These as the models the plugin's directories declare."""
    monkeypatch.setattr(models, "declared", lambda: list(declared))


def resolved(architecture: str = GLM) -> type:
    """The class sglang builds a model of the architecture of, as its loader finds it."""
    return registry.ModelRegistry.resolve_model_cls([architecture])[0]


def test_sglang_resolves_an_architecture_to_the_class_declared_for_it(monkeypatch, glm, logged):
    theirs = resolved()
    others = {name: cls for name, cls in registry.ModelRegistry.models.items() if name != GLM}
    declare(monkeypatch, glm)
    models.register()
    assert resolved() is glm.cls and issubclass(glm.cls, theirs)
    assert logged == [f"{glm.cls.__module__}:{GLM} serves {GLM}"]
    models.register()  # again: nothing changes
    assert resolved() is glm.cls
    assert {name: cls for name, cls in registry.ModelRegistry.models.items() if name != GLM} == others


@pytest.mark.parametrize("off", ["AKLR_PLUGIN", "AKLR_PLUGIN_SGLANG"])
def test_switched_off_the_architecture_is_sglangs(monkeypatch, glm, logged, off):
    theirs = resolved()
    declare(monkeypatch, glm)
    monkeypatch.setenv(off, "0")
    models.register()
    assert resolved() is theirs and not logged


def test_a_model_for_another_sglang_is_left_to_sglang_and_the_others_are_registered(
    monkeypatch, made, glm, logged
):
    theirs = resolved(DEEPSEEK)
    other = made(SUBCLASS.format(module="deepseek_v2", name=DEEPSEEK, of=DEEPSEEK), DEEPSEEK)
    declare(monkeypatch, SglModel(architecture=DEEPSEEK, cls=other, version="==0.0.1"), glm)
    models.register()
    assert resolved(DEEPSEEK) is theirs
    assert resolved() is glm.cls
    assert [" serves " in line for line in logged] == [False, True] and "is not ==0.0.1" in logged[0]


@pytest.mark.parametrize(
    ("source", "name", "architecture", "error"),
    [
        # sglang has no model of the architecture: nothing to take the place of
        (
            "import torch\n\n\nclass NoSuchForCausalLM(torch.nn.Module):\n    pass\n",
            "NoSuchForCausalLM",
            "NoSuchForCausalLM",
            "sglang has no model of architecture NoSuchForCausalLM",
        ),
        # not a subclass of sglang's class for the architecture
        (
            "import torch\n\n\nclass DeepseekV3ForCausalLM(torch.nn.Module):\n    pass\n",
            DEEPSEEK,
            DEEPSEEK,
            "does not inherit sglang's <class 'sglang.srt.models.deepseek_v2.DeepseekV3ForCausalLM'>",
        ),
        # the class has another name than its architecture's, which sglang registers a class by
        (
            SUBCLASS.format(module="deepseek_v2", name="Other", of=DEEPSEEK),
            "Other",
            DEEPSEEK,
            r"its EntryClass is to name the classes it declares.*\['DeepseekV3ForCausalLM'\]",
        ),
    ],
)
def test_what_fails_a_check_raises_and_nothing_is_registered(
    monkeypatch, made, glm, source, name, architecture, error
):
    other = made(source, name)
    before = dict(registry.ModelRegistry.models)
    declare(monkeypatch, glm, SglModel(architecture=architecture, cls=other, version=">=0"))
    with pytest.raises(ValueError, match=error):
        models.register()
    assert registry.ModelRegistry.models == before


def test_an_architecture_two_classes_name_raises(monkeypatch, made, glm):
    other = made(SUBCLASS.format(module="glm4_moe", name=GLM, of=GLM), GLM)
    before = dict(registry.ModelRegistry.models)
    declare(monkeypatch, glm, SglModel(architecture=GLM, cls=other, version=">=0"))
    named = f"{GLM} is named by {glm.cls.__module__}:{GLM} and {other.__module__}:{GLM}"
    with pytest.raises(ValueError, match=named):
        models.register()
    assert registry.ModelRegistry.models == before


def test_an_architecture_another_plugin_has_registered_raises_and_names_the_way_to_choose(monkeypatch, glm):
    class Theirs(torch.nn.Module):
        pass

    registry.ModelRegistry.models[GLM] = Theirs
    declare(monkeypatch, glm)
    with pytest.raises(ValueError, match=f"another plugin has a class for {GLM} too.*SGLANG_PLUGINS"):
        models.register()
    assert registry.ModelRegistry.models[GLM] is Theirs


def test_a_directory_that_does_not_import_raises(tmp_path, monkeypatch):
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "__init__.py").write_text("raise RuntimeError('broken')\n")
    monkeypatch.setattr(models, "__path__", [*models.__path__, str(tmp_path)])
    with pytest.raises(RuntimeError, match="broken"):
        models.declared()


def test_the_decorator_declares_the_class_and_leaves_it_as_it_is():
    class Made(torch.nn.Module):
        pass

    assert models.sgl_model(architecture=GLM, version=">=0")(Made) is Made
    assert models._declared[-1] == SglModel(architecture=GLM, cls=Made, version=">=0")
    assert models._declared[-1] not in models.declared()  # not of a directory of the plugin
