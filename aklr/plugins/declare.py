# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the plugins' modules do alike with their declarations: gather those of their directories, keep
those for the libraries installed, log what is served and what is not, and check what a subclass overrides
of an engine's class. What a module checks beyond that, and how it registers with its engine, is its own.
"""

import importlib
import importlib.util
import inspect
import pkgutil
import sys
from collections.abc import Callable, Sequence
from types import FunctionType
from typing import TypeVar

from aklr.core.logger import logger
from aklr.core.platform.versions import unsatisfied_requirements, version

D = TypeVar("D")


def gather(
    package: str,
    file: str | None,
    engine: str,
    declared: Sequence[D],
    module_of: Callable[[D], str],
    *,
    nested: bool = False,
) -> list[D]:
    """The declarations made in the directories of package, each in its <file>.py, which is imported for
    it; without a file, in the directory's __init__.py. The directories right under package, or with nested
    those at any depth. module_of gives the module a declaration was made in: one made elsewhere is not
    among them. A file that makes none for the engine installed is logged.
    """
    found: list[D] = []
    walk = pkgutil.walk_packages if nested else pkgutil.iter_modules
    for module in walk(sys.modules[package].__path__, f"{package}."):
        name = f"{module.name}.{file}" if file else module.name
        spec = importlib.util.find_spec(name) if module.ispkg else None
        # a directory named as the file is a directory of its own, not the file
        if spec is None or (file and spec.submodule_search_locations is not None):
            continue
        importlib.import_module(name)
        here = [declaration for declaration in declared if module_of(declaration) == name]
        if not here:
            installed = f"{engine} {version(engine)}"
            logger.info("%s is not served: it declares nothing for %s", name, installed, once=True)
        found += here
    return found


def is_for_installed(name: str, *requires: dict[str, str]) -> bool:
    """Whether the installed libraries meet each of requires. What they miss is logged against name."""
    # once each: an operator's requires mostly misses the version its declaration does
    unsatisfied = dict.fromkeys(message for one in requires for message in unsatisfied_requirements(one))
    if unsatisfied:
        logger.info("%s is not served: %s", name, "; ".join(unsatisfied), once=True)
    return not unsatisfied


def log_served(name: str, target: str) -> None:
    logger.info("%s serves %s", name, target, once=True)


def path(cls: type) -> str:
    """A class as "module:name", as the log and the errors name a class of AKLR's."""
    return f"{cls.__module__}:{cls.__qualname__}"


def engine_class(cls: type, target: str) -> type:
    """The engine's class that cls takes the place of: target, its full name, the module that defines it
    and its name. Raises ValueError unless there is such a class and cls inherits it, and nothing else.
    """
    try:
        original = pkgutil.resolve_name(target)
    except (ImportError, AttributeError, ValueError):
        raise ValueError(f"{path(cls)}: there is no {target}") from None
    if not isinstance(original, type) or f"{original.__module__}.{original.__qualname__}" != target:
        raise ValueError(f"{path(cls)}: {target} is not a class, named by the module that defines it")
    if cls.__bases__ != (original,):
        raise ValueError(f"{path(cls)} is not a subclass of {target} alone")
    return original


def check_overrides(cls: type, original: type, target: str, forward_as: str = "forward") -> None:
    """Raises ValueError unless each method cls defines, but __init__, is a method of original, the engine's
    class named target, with its parameters by name, kind and default, and cls defines one at the least.
    Its forward is to take the parameters of original's forward_as: the forward of some of an engine's
    classes takes any.
    """
    methods = [
        name
        for name, value in vars(cls).items()
        if name != "__init__" and isinstance(value, (FunctionType, staticmethod, classmethod))
    ]
    if not methods:
        raise ValueError(f"{path(cls)} overrides no method of {target}")
    for name in methods:
        of = forward_as if name == "forward" else name
        if not callable(getattr(original, of, None)):
            raise ValueError(f"{path(cls)} defines {name}, which {target} has not")
        takes, wanted = _parameters(cls, name), _parameters(original, of)
        if takes != wanted:
            raise ValueError(f"{path(cls)}.{name} takes {takes}, {target}.{of} takes {wanted}")


def _parameters(cls: type, method: str) -> inspect.Signature:
    """The parameters a method of cls is called with: without self, and without annotations."""
    parameters = list(inspect.signature(getattr(cls, method)).parameters.values())
    if not isinstance(inspect.getattr_static(cls, method), (staticmethod, classmethod)):
        parameters = parameters[1:]  # self
    return inspect.Signature([p.replace(annotation=inspect.Parameter.empty) for p in parameters])
