# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The vLLM plugin's models: an architecture of vLLM's found to be the class declared for it, and what is
checked before a class is registered, on classes made up for the test. Run where vLLM is installed.
"""

import importlib
import itertools
from types import SimpleNamespace

import pytest
import torch

from aklr.plugins.vllm import models
from aklr.plugins.vllm.models import VllmModel

pytest.importorskip("vllm")

GLM, DEEPSEEK = "GlmMoeDsaForCausalLM", "DeepseekV32ForCausalLM"  # two architectures vLLM has a model of
SOURCE = (
    "from vllm.models.deepseek_v32 import DeepseekV32ForCausalLM\n\n\n"
    "class Ours(DeepseekV32ForCausalLM):\n    pass\n"
)
numbers = itertools.count()


@pytest.fixture
def made(tmp_path, monkeypatch):
    """Makes a subclass of a model of vLLM's, in a module of the test's own, and gives it: each in a module
    of another name, as vLLM imports a model's class by its module.
    """
    monkeypatch.syspath_prepend(tmp_path)

    def make() -> type:
        name = f"aklr_test_model_{next(numbers)}"
        (tmp_path / f"{name}.py").write_text(SOURCE)
        importlib.invalidate_caches()  # the file is new since the directory was last looked into
        return importlib.import_module(name).Ours

    return make


def declare(monkeypatch, *declared: VllmModel) -> None:
    """These as the models the plugin's directories declare."""
    monkeypatch.setattr(models, "declared", lambda: list(declared))


def resolved(architecture: str = GLM) -> type:
    """The class vLLM builds a model of the architecture of, as its loader finds it."""
    from vllm import ModelRegistry

    config = SimpleNamespace(model_impl="vllm", runner_type="generate", convert_type="none")
    return ModelRegistry.resolve_model_cls(architecture, config)[0]


def test_vllm_resolves_an_architecture_to_the_class_declared_for_it(monkeypatch, made, logged):
    ours = made()
    assert resolved() is not ours
    declare(monkeypatch, VllmModel(architecture=GLM, cls=ours, version=">=0"))
    models.register()
    assert resolved() is ours
    assert logged == [f"{ours.__module__}:Ours serves {GLM}"]
    models.register()  # again: nothing changes
    assert resolved() is ours


@pytest.mark.parametrize("off", ["AKLR_PLUGIN", "AKLR_PLUGIN_VLLM"])
def test_switched_off_the_architecture_is_vllms(monkeypatch, made, logged, off):
    theirs = resolved()
    declare(monkeypatch, VllmModel(architecture=GLM, cls=made(), version=">=0"))
    monkeypatch.setenv(off, "0")
    models.register()
    assert resolved() is theirs and not logged


@pytest.mark.parametrize(
    ("architecture", "error"),
    [
        (GLM, f"{GLM} is named by "),  # two declare the architecture
        ("NoSuchForCausalLM", "vLLM has no model of architecture NoSuchForCausalLM"),  # nothing to replace
    ],
)
def test_what_fails_a_check_raises_and_nothing_is_registered(monkeypatch, made, architecture, error):
    from vllm import ModelRegistry

    before = dict(ModelRegistry.models)
    declared = [
        VllmModel(architecture=name, cls=made(), version=">=0") for name in (DEEPSEEK, GLM, architecture)
    ]
    declare(monkeypatch, *declared)
    with pytest.raises(ValueError, match=error):
        models.register()
    assert ModelRegistry.models == before


def test_a_model_for_another_vllm_is_left_to_vllm_and_the_others_are_registered(monkeypatch, made, logged):
    from vllm import ModelRegistry

    theirs, ours = ModelRegistry.models[DEEPSEEK], made()
    declare(
        monkeypatch,
        VllmModel(architecture=DEEPSEEK, cls=made(), version="==0.0.1"),
        VllmModel(architecture=GLM, cls=ours, version=">=0"),
    )
    models.register()
    assert ModelRegistry.models[DEEPSEEK] is theirs
    assert resolved() is ours
    assert [" serves " in line for line in logged] == [False, True] and "is not ==0.0.1" in logged[0]


@pytest.mark.parametrize("theirs", ["their_plugin.model:Theirs", torch.nn.Identity])
def test_an_architecture_another_plugin_has_registered_raises_and_names_the_way_to_choose(
    monkeypatch, made, theirs
):
    from vllm import ModelRegistry

    ModelRegistry.register_model(GLM, theirs)
    registered = ModelRegistry.models[GLM]
    declare(monkeypatch, VllmModel(architecture=GLM, cls=made(), version=">=0"))
    with pytest.raises(ValueError, match=f"another plugin has a class for {GLM} too.*VLLM_PLUGINS"):
        models.register()
    assert ModelRegistry.models[GLM] is registered


def test_a_directory_that_does_not_import_raises(tmp_path, monkeypatch):
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "__init__.py").write_text("raise RuntimeError('broken')\n")
    monkeypatch.setattr(models, "__path__", [*models.__path__, str(tmp_path)])
    with pytest.raises(RuntimeError, match="broken"):
        models.declared()


def test_the_decorator_declares_the_class_and_leaves_it_as_it_is():
    class Made(torch.nn.Module):
        pass

    assert models.vllm_model(architecture=GLM, version=">=0")(Made) is Made
    assert models._declared[-1] == VllmModel(architecture=GLM, cls=Made, version=">=0")
    assert models._declared[-1] not in models.declared()  # not of a directory of the plugin
