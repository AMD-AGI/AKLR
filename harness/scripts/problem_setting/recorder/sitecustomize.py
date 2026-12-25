# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The shape pass's call recorder: put this directory first on a server's PYTHONPATH and set

    PS_CALLS="<module>:<qualified name>[|<module>:<qualified name>...]"
    PS_CALLS_OUT=<directory>
    PS_CALLS_ARMED=<file>        (optional) record nothing until it exists
    PS_CALLS_PER_ROWS=<n>        (optional, 8) calls kept a row count

Rank 0's process wraps each function once its module is imported and keeps, for each row count (the first dim of the
first tensor argument), its first calls once the armed file exists (a server's start runs dummy batches at row counts
of its own), as an fk-calls/1 document <function>.<pid>.calls.json: every argument by name, a tensor's shape, dtype,
strides, the plain attributes set on it and an integer tensor's range, a dataclass's or NamedTuple's fields beside it as `<argument>.<field>`, and
the call's site. Only eager calls reach Python: a graph replay runs none, so serve without graphs.

The image's own sitecustomize, which this one hides, runs after it.
"""

from __future__ import annotations

import dataclasses
import functools
import importlib.abc
import importlib.util
import inspect
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path


def shape_doc(value):
    import torch

    if torch.is_tensor(value):
        doc = {"shape": list(value.shape), "dtype": str(value.dtype).replace("torch.", "")}
        if value.layout == torch.strided:
            doc["stride"] = list(value.stride())
        if value.dtype in (torch.int16, torch.int32, torch.int64) and 0 < value.numel() <= 1 << 24:
            doc["min"], doc["max"] = int(value.min()), int(value.max())
        # the marks its owner set on it (a weight stored preshuffled says so there, not in its strides)
        doc["attrs"] = {
            k: v for k, v in getattr(value, "__dict__", {}).items() if isinstance(v, (bool, int, float, str))
        }
        return doc
    if isinstance(value, (tuple, list)):
        return [shape_doc(v) for v in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return type(value).__name__


def fields(value) -> dict | None:
    """A dataclass's or a NamedTuple's fields by name, else None."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: getattr(value, f.name, None) for f in dataclasses.fields(value)}
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return dict(zip(value._fields, value))
    return None


def flattened(arguments: dict, depth: int = 2) -> dict:
    """The arguments with the fields of those that hold some beside them, `depth` levels down: a router's config
    object carries its top-k and score bias."""
    import torch

    out = dict(arguments)
    for name, value in arguments.items():
        for field, held in (fields(value) or {}).items():
            if torch.is_tensor(held) or held is None or isinstance(held, (bool, int, float, str)):
                out[f"{name}.{field}"] = held
            elif depth > 1 and fields(held) is not None:
                out |= flattened({f"{name}.{field}": held}, depth - 1)
    return out


def rank() -> int:
    import torch

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return int(os.environ.get("RANK") or 0)


ARMED = []  # the armed file seen once: no more looking


def wanted() -> bool:
    armed = os.environ.get("PS_CALLS_ARMED")
    if armed and not ARMED:
        if not os.path.exists(armed):
            return False
        ARMED.append(True)
    return rank() == 0


def wrap(function, dotted: str, out: Path, per_rows: int):
    import torch

    signature = inspect.signature(function)
    seen, documents = Counter(), []
    name = re.sub(r"\W", "_", dotted.split(":")[-1])
    path = out / f"{name}.{os.getpid()}.calls.json"

    @functools.wraps(
        function
    )  # a caller that asks what the function takes is answered as without the recorder
    def wrapped(*args, **kwargs):
        try:
            if not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()) and wanted():
                bound = signature.bind(*args, **kwargs)
                arguments = flattened({k: v for k, v in bound.arguments.items() if k not in ("self", "cls")})
                rows = next(
                    (int(v.shape[0]) for v in arguments.values() if torch.is_tensor(v) and v.dim()), None
                )
                if seen[rows] < per_rows:
                    seen[rows] += 1
                    caller = sys._getframe(1)
                    documents.append(
                        {
                            "rows": rows,
                            "site": [
                                f"{caller.f_code.co_filename}:{caller.f_lineno} {caller.f_code.co_name}"
                            ],
                            "args": {k: shape_doc(v) for k, v in arguments.items()},
                        }
                    )
                    path.write_text(
                        json.dumps({"format": "fk-calls/1", "function": dotted, "calls": documents}, indent=1)
                    )
        except Exception as error:  # noqa: BLE001 -- a recorder never breaks the server
            print(f"[problem_setting calls] {type(error).__name__}: {error}", file=sys.stderr)
        return function(*args, **kwargs)

    return wrapped


def install(module, qualified: str, dotted: str, out: Path, per_rows: int) -> None:
    owner, _, attr = qualified.rpartition(".")
    holder = module
    for part in owner.split(".") if owner else []:
        holder = getattr(holder, part)
    raw = inspect.getattr_static(holder, attr)
    kind = type(raw) if isinstance(raw, (staticmethod, classmethod)) else None
    wrapped = wrap(raw.__func__ if kind else raw, dotted, out, per_rows)
    setattr(holder, attr, kind(wrapped) if kind else wrapped)


class Finder(importlib.abc.MetaPathFinder):
    """Runs `then` on a module right after it is first imported."""

    def __init__(self, name: str, then):
        self.name, self.then = name, then

    def find_spec(self, fullname, path, target=None):
        if fullname != self.name:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            self.then(module)

        spec.loader.exec_module = exec_module
        return spec


def start() -> None:
    out = Path(os.environ["PS_CALLS_OUT"])
    out.mkdir(parents=True, exist_ok=True)
    per_rows = int(os.environ.get("PS_CALLS_PER_ROWS") or 8)
    by_module: dict[str, list[tuple[str, str]]] = {}
    for dotted in filter(None, (s.strip() for s in os.environ["PS_CALLS"].split("|"))):
        name, _, qualified = dotted.partition(":")
        by_module.setdefault(name, []).append((qualified, dotted))
    for name, wanted_here in by_module.items():

        def then(module, wanted_here=wanted_here):
            for qualified, dotted in wanted_here:
                try:
                    install(module, qualified, dotted, out, per_rows)
                except Exception as error:  # noqa: BLE001 -- one missing function leaves the others
                    print(f"[problem_setting calls] {dotted} not wrapped: {error!r}", file=sys.stderr)

        if name in sys.modules:
            then(sys.modules[name])
        else:
            sys.meta_path.insert(0, Finder(name, then))


def chain() -> None:
    """Run the sitecustomize this one hides, the next on sys.path."""
    here = Path(__file__).resolve().parent
    for entry in sys.path:
        found = Path(entry or ".").resolve() / "sitecustomize.py"
        if found.parent != here and found.is_file():
            spec = importlib.util.spec_from_file_location("_hidden_sitecustomize", found)
            spec.loader.exec_module(importlib.util.module_from_spec(spec))
            return


if os.environ.get("PS_CALLS"):
    start()
chain()
