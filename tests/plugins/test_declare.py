# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the plugins' modules do alike with their declarations, on a package and an engine made up for the
test: no engine is needed.
"""

import importlib
import itertools
import sys
import types

import pytest
import torch

from aklr.plugins import declare

TORCH = f"torch {torch.__version__}"
ENGINE = "aklr_test_engine.layers"
# the engine's side: a class with two methods, a function, and a class it imported from elsewhere
THEIRS = """
from collections import OrderedDict


class Scale:
    def forward(self, *args, **kwargs):
        return self.forward_native(*args, **kwargs)

    def forward_native(self, x, factor=2.0):
        return x * factor

    @staticmethod
    def limit(x):
        return x


def scale(x):
    return x
"""
numbers = itertools.count()


@pytest.fixture
def package(tmp_path, monkeypatch):
    """Makes a package of the test's own, as a plugin's module is: each directory given by its name, with
    the source of its thing.py, or of its __init__.py where it has none. A source declares by appending
    its module's name to the package's declared. Gives the package's name.
    """
    monkeypatch.syspath_prepend(tmp_path)

    def make(directories: dict[str, str | None], file: str | None = "thing") -> str:
        name = f"aklr_test_declare_{next(numbers)}"
        (tmp_path / name).mkdir()
        (tmp_path / name / "__init__.py").write_text("declared = []\n")
        for directory, source in directories.items():
            (tmp_path / name / directory).mkdir()
            (tmp_path / name / directory / "__init__.py").write_text((source or "") if file is None else "")
            if file is not None and source is not None:
                (tmp_path / name / directory / f"{file}.py").write_text(source)
        importlib.invalidate_caches()
        importlib.import_module(name)
        return name

    return make


def gathered(name: str, file: str | None = "thing") -> list[str]:
    return declare.gather(name, file, "torch", sys.modules[name].declared, lambda module: module)


@pytest.fixture
def theirs(monkeypatch):
    """The engine's module, of the source above."""
    module = types.ModuleType(ENGINE)
    exec(THEIRS, module.__dict__)
    monkeypatch.setitem(sys.modules, "aklr_test_engine", types.ModuleType("aklr_test_engine"))
    monkeypatch.setitem(sys.modules, ENGINE, module)
    monkeypatch.setattr(sys.modules["aklr_test_engine"], "layers", module, raising=False)
    return module


def subclass(*bases: type, **methods) -> type:
    """A class named Ours of these bases that defines these methods."""
    return type("Ours", bases, methods)


DECLARES = "import sys\n\nsys.modules[__name__.split('.')[0]].declared.append(__name__)\n"


def test_the_declarations_of_a_packages_directories_are_gathered_each_from_its_file(package):
    name = package({"first": DECLARES, "second": None, "third": DECLARES})  # second has no thing.py
    sys.modules[name].declared.append("elsewhere.thing")  # made elsewhere: not among them
    assert gathered(name) == [f"{name}.first.thing", f"{name}.third.thing"]


def test_nested_the_directories_at_any_depth_are_gathered(package, tmp_path):
    name = package({"first": DECLARES, "group": None})
    for directory in ("first/inner", "group/deep"):  # under one that declares, and under one that does not
        (tmp_path / name / directory).mkdir()
        (tmp_path / name / directory / "__init__.py").write_text("")
        (tmp_path / name / directory / "thing.py").write_text(DECLARES)
    assert gathered(name) == [f"{name}.first.thing"]
    found = declare.gather(
        name, "thing", "torch", sys.modules[name].declared, lambda module: module, nested=True
    )
    assert found == [f"{name}.first.thing", f"{name}.first.inner.thing", f"{name}.group.deep.thing"]


def test_nested_a_directory_named_as_the_file_is_a_directory(package, tmp_path, logged):
    name = package({"group": None})
    (tmp_path / name / "group" / "thing").mkdir()  # as the engine's file group/thing.py has it
    (tmp_path / name / "group" / "thing" / "__init__.py").write_text("")
    (tmp_path / name / "group" / "thing" / "thing.py").write_text(DECLARES)
    found = declare.gather(
        name, "thing", "torch", sys.modules[name].declared, lambda module: module, nested=True
    )
    assert found == [f"{name}.group.thing.thing"]
    assert logged == []


def test_a_file_that_declares_nothing_for_the_engine_installed_is_logged(package, logged):
    name = package({"first": DECLARES, "second": ""})
    assert gathered(name) == [f"{name}.first.thing"]
    assert logged == [f"{name}.second.thing is not served: it declares nothing for {TORCH}"]


def test_without_a_file_a_directory_declares_in_its_init(package):
    name = package({"first": DECLARES}, file=None)
    assert gathered(name, file=None) == [f"{name}.first"]


def test_a_file_that_does_not_import_raises(package):
    name = package({"first": "raise RuntimeError('broken')\n"})
    with pytest.raises(RuntimeError, match="broken"):
        gathered(name)


def test_what_the_installed_libraries_miss_is_logged_once_and_what_is_served_too(logged):
    assert declare.is_for_installed("ours", {"torch": ">=0"})
    assert not logged
    old = {"torch": "==0.0.1"}  # twice, as a declaration's version and its operator's requires may miss alike
    assert not declare.is_for_installed("ours", old, old)
    assert logged == [f"ours is not served: {TORCH} is not ==0.0.1"]
    declare.log_served("ours", "theirs")
    assert logged[1:] == ["ours serves theirs"]


def test_a_class_is_named_by_its_module_and_name():
    assert declare.path(torch.nn.Identity) == "torch.nn.modules.linear:Identity"


def test_the_engines_class_is_the_one_a_subclass_inherits_alone(theirs):
    assert declare.engine_class(subclass(theirs.Scale), f"{ENGINE}.Scale") is theirs.Scale


@pytest.mark.parametrize(
    ("target", "bases", "error"),
    [
        ("Missing", lambda m: (m.Scale,), "there is no"),
        ("scale", lambda m: (m.Scale,), "is not a class"),  # a function
        ("OrderedDict", lambda m: (m.OrderedDict,), "is not a class"),  # named by a module that imported it
        ("Scale", lambda m: (object,), "is not a subclass"),
        ("Scale", lambda m: (subclass(m.Scale),), "is not a subclass"),  # through another class
        ("Scale", lambda m: (m.Scale, dict), "is not a subclass"),  # and of another class
    ],
)
def test_a_class_that_does_not_inherit_the_engines_alone_is_refused(theirs, target, bases, error):
    with pytest.raises(ValueError, match=error):
        declare.engine_class(subclass(*bases(theirs)), f"{ENGINE}.{target}")


@pytest.mark.parametrize(
    "methods",
    [
        {"forward_native": lambda self, x, factor=2.0: x},
        {"limit": staticmethod(lambda x: x)},
        {"forward_native": lambda self, x, factor=2.0: x, "__init__": lambda self: None},
    ],
)
def test_a_subclass_may_override_a_method_of_the_engines_with_its_parameters(theirs, methods):
    declare.check_overrides(subclass(theirs.Scale, **methods), theirs.Scale, "Scale")


@pytest.mark.parametrize(
    ("methods", "error"),
    [
        ({}, "overrides no method"),
        ({"__init__": lambda self: None}, "overrides no method"),
        ({"scaled": lambda self, x: x}, "defines scaled, which Scale has not"),
        ({"forward_native": lambda self, x: x}, "forward_native takes"),  # a parameter missing
        ({"forward_native": lambda self, x, factor=3.0: x}, "forward_native takes"),  # another default
        ({"forward_native": lambda self, y, factor=2.0: y}, "forward_native takes"),  # another name
    ],
)
def test_a_subclass_that_overrides_otherwise_is_refused(theirs, methods, error):
    with pytest.raises(ValueError, match=error):
        declare.check_overrides(subclass(theirs.Scale, **methods), theirs.Scale, "Scale")


def test_a_forward_may_be_held_to_the_parameters_of_another_method_of_the_engines(theirs):
    """An engine's forward may take anything and hand it on: the subclass's is to take what that takes."""
    ours = subclass(theirs.Scale, forward=lambda self, x, factor=2.0: x)
    with pytest.raises(ValueError, match="forward takes"):
        declare.check_overrides(ours, theirs.Scale, "Scale")
    declare.check_overrides(ours, theirs.Scale, "Scale", forward_as="forward_native")
