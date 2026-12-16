"""Per-model adapters: what the tools cannot read from a trace or from the framework's code, one module a model,
named by the model's key (the stem of its page under references/models/: `deepseek_v41`).

`fuse_kernel stages` reads a module's stages, points and Session (stages.py's docstring). For `scaffold
--from-trace` a module has one function:

    calls(*, op: str, caller: str, params: list[str], tensors: list[str], config: dict, tp: int,
          rows: list[int], source) -> dict

the calls (fk-calls/1, fuse_kernel/shapes.py) the model makes of `caller` (the impl of the opaque op `op`; `params`
its parameters, `tensors` those the new op takes) at tensor parallelism `tp`, at each of `rows`, from the model's
`config` (its config.json) and the framework's `source` (entry.Source); it raises AdapterError for a caller it
knows nothing of. A capture of the function's calls (fk-calls/1 too) needs no adapter.
"""

from __future__ import annotations

import importlib
import json
import pkgutil
from pathlib import Path


class AdapterError(ValueError):
    pass


def keys() -> list[str]:
    return sorted(m.name for m in pkgutil.iter_modules(__path__) if not m.name.startswith("_"))


def load(key: str):
    if key not in keys():
        raise AdapterError(
            f"this model has no adapter: {key!r} (adapters: {', '.join(keys()) or 'none'}): give the shapes with "
            f"--calls (a capture of the function's calls, fk-calls/1), or write fuse_kernel/adapters/{key}.py"
        )
    return importlib.import_module(f"{__name__}.{key}")


def read_config(path: Path) -> dict:
    """A model's config.json: the first JSON document in the file (a copy can hold it twice), its text_config
    merged over it where it has one."""
    text = Path(path).read_text()
    config, _ = json.JSONDecoder().raw_decode(text.lstrip())
    return {**config, **config.get("text_config", {})}
