"""Captured calls (`serve_trace.sh --capture`, capture/sitecustomize.py) read back, for hits, rescenario and opcheck
--inputs.

A capture keeps a tensor once: a weight's scales are the same tensor call after call (Qwen3.8-Flash-Next: 46 calls,
4.4 GB, each with its own copy), so a later call names the record that holds it, `{"same_as": [file, name]}`,
and `load` puts the tensor back. A record pickles the framework's enums (aiter's ActivationType, QuantType):
aiter is imported before the first load (in opcheck after AKLR's kernel tracer, which has to load first).
"""

from __future__ import annotations

from pathlib import Path


def load(path, resolve: bool = True, cache: dict | None = None) -> dict:
    """The record at `path`, memory-mapped (its axes read without its tensors); with `resolve`, every tensor a
    call shares with an earlier one taken from the record that holds it (`cache`: records read so far, by file)."""
    import torch

    _import_framework()
    record = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if not resolve:
        return record
    cache = {} if cache is None else cache
    call = record.get("call") or {}
    for name, value in list(call.items()):
        if isinstance(value, dict) and "same_as" in value:
            file, key = value["same_as"]
            if file not in cache:
                cache[file] = torch.load(
                    Path(path).parent / file, map_location="cpu", weights_only=False, mmap=True
                )
            call[name] = cache[file]["call"][key]
    return record


def _import_framework() -> None:
    try:
        import aiter  # noqa: F401
    except ImportError:
        pass
