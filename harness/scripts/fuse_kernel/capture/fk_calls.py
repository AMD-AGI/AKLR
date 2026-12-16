"""Capture a framework function's served calls, not an AKLR op's: put this directory first on the server's PYTHONPATH
(sitecustomize.py loads this) and set

    FK_CALLS="<module>:<qualified name>;<calls kept a row count>;<output directory>[;<every k-th call>]"

several functions in one server, `|` between them (an eager serve is a cold start each: MiniMax-M3.1's MSA entry
and its MXFP8 GEMMs in one). A custom op's impl is held by torch.ops from its registration on: replacing the module's
name catches none of its calls; capture the Python function that calls the op (vLLM's `rocm_mxfp8_block32_gemm_quant`
for `_rocm_mxfp8_block32_gemm_quant_impl`, the same parameters), which a caller importing it by name gets wrapped.

e.g. `vllm._aiter_ops:rocm_aiter_ops.triton_sparse_mla_fwd`, the call a model's attention backend makes into a
library kernel. Every process that imports the module wraps the function and saves, for each row count (the first
dimension of the first tensor argument), the first calls: {"function", "rows", "args"} with every argument by
name, a tensor up to FK_CAPTURE_MAX_MB (64) copied to the host, a larger one (a KV pool, a weight) as its
{"shape", "dtype", "stride"} only, one file a call (`fuse_kernel replay` draws those and calls the function on the
rest), and an fk-calls/1 document of the shapes, <function>.<pid>.calls.json (`scaffold --calls`), an integer
tensor's least and most values with them (an index's range: whether -1 pads it), and each tensor's strides,
storage offset and address (`key-check --calls`: a slice's strides and a view's alignment and overlaps are what a
dispatch key turns a call away for, which a kept copy loses). Only eager calls carry served
values: a graph replay never runs Python, so serve without graphs (`serve_trace.sh --calls`).

What a capture keeps: the calls of the ranks FK_CALLS_RANKS names (default 0; `all`: every process, a file set
each: four TP ranks wrote one MiniMax-M3.1 capture's 136 GB four times over); with FK_CALLS_ARMED (a file
`serve_trace.sh --calls` creates once the server is ready) none before that file exists, so the start's dummy
runs (the profile run, the KV sizing, at their own row counts) take no row count's quota; with FK_CALLS_PT=0 the
fk-calls/1 document only, no file a call (enough for `scaffold --calls`; `replay` needs the files).
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import inspect
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path


def described(value):
    """A tensor too large to keep: what a replay needs to draw one like it."""
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype).replace("torch.", ""),
        "stride": list(value.stride()),
    }


def kept(value, limit: int):
    import torch

    if torch.is_tensor(value):
        if value.numel() * value.element_size() > limit:
            return described(value)
        return value.detach().to("cpu", copy=True)
    if isinstance(value, (tuple, list)):
        return type(value)(kept(v, limit) for v in value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


_RANGED = 1 << 24  # an integer tensor up to this many values has its range documented


def shape_doc(value):
    import torch

    if torch.is_tensor(value):
        doc = {"shape": list(value.shape), "dtype": str(value.dtype).replace("torch.", "")}
        if value.layout == torch.strided:  # what a dispatch key reads besides (`fuse_kernel key-check`)
            doc["stride"] = list(value.stride())
            if value.storage_offset():
                doc["storage_offset"] = value.storage_offset()
            doc["ptr"] = value.data_ptr()
        if value.dtype in (torch.int16, torch.int32, torch.int64) and 0 < value.numel() <= _RANGED:
            doc["min"], doc["max"] = int(value.min()), int(value.max())
        return doc
    if isinstance(value, (tuple, list)):
        return [shape_doc(v) for v in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return type(value).__name__


def _with_module_tensors(arguments: dict) -> dict:
    """The arguments, a module's tensors beside it as `<name>.<attribute>` (its own parameters, buffers and tensor
    attributes, not its children's): vLLM's linear kernels take the layer and read `layer.weight` and
    `layer.weight_scale` inside, so the weight's shape is the module's to say."""
    import torch

    out = dict(arguments)
    for name, value in arguments.items():
        if not isinstance(value, torch.nn.Module):
            continue
        tensors = dict(value.named_parameters(recurse=False)) | dict(value.named_buffers(recurse=False))
        tensors |= {k: v for k, v in vars(value).items() if torch.is_tensor(v) and not k.startswith("_")}
        for attribute, tensor in sorted(tensors.items()):
            out[f"{name}.{attribute}"] = tensor
    return out


def _rows(arguments: dict) -> int | None:
    import torch

    for value in arguments.values():
        if torch.is_tensor(value) and value.dim():
            return int(value.shape[0])
    return None


def _rank() -> int:
    import torch

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")) or 0)


_ARMED = []  # FK_CALLS_ARMED seen once: no more looking for it (a stat on the NFS a call)


def _wanted() -> bool:
    """Whether this process keeps its calls now: its rank is one FK_CALLS_RANKS names, and FK_CALLS_ARMED (if set)
    exists."""
    ranks = os.environ.get("FK_CALLS_RANKS", "0").strip()
    if ranks != "all" and _rank() not in {int(r) for r in ranks.split(",") if r.strip()}:
        return False
    armed = os.environ.get("FK_CALLS_ARMED")
    if armed and not _ARMED:
        if not os.path.exists(armed):
            return False
        _ARMED.append(True)
    return True


def wrap(function, dotted: str, per_rows: int, out: Path, every: int):
    import torch

    signature = inspect.signature(function)
    limit = int(os.environ.get("FK_CAPTURE_MAX_MB", "64")) << 20
    files = os.environ.get("FK_CALLS_PT", "1") != "0"
    calls, seen, documents = Counter(), Counter(), []
    name = re.sub(r"\W", "_", dotted.split(":")[-1])

    def wrapped(*args, **kwargs):
        try:
            if not torch.cuda.is_current_stream_capturing() and _wanted():
                bound = signature.bind(*args, **kwargs)
                arguments = {k: v for k, v in bound.arguments.items() if k not in ("self", "cls")}
                rows = _rows(arguments)
                arguments = _with_module_tensors(arguments)
                calls[rows] += 1
                if seen[rows] < per_rows and (calls[rows] - 1) % every == 0:
                    seen[rows] += 1
                    file = f"{name}.{os.getpid()}.{sum(seen.values())}.pt"
                    if files:
                        record = {
                            "function": dotted,
                            "rows": rows,
                            "args": {k: kept(v, limit) for k, v in arguments.items()},
                        }
                        torch.save(record, out / file)
                    documents.append({"rows": rows, "args": {k: shape_doc(v) for k, v in arguments.items()}})
                    (out / f"{name}.{os.getpid()}.calls.json").write_text(
                        json.dumps({"format": "fk-calls/1", "function": dotted, "calls": documents}, indent=1)
                    )
        except Exception as error:  # noqa: BLE001 -- a capture never breaks the server
            print(f"[fk calls] {type(error).__name__}: {error}", file=sys.stderr)
        return function(*args, **kwargs)

    return wrapped


def _install(module, qualified: str, dotted: str, per_rows: int, out: Path, every: int) -> None:
    owner, _, attr = qualified.rpartition(".")
    holder = module
    for part in owner.split(".") if owner else []:
        holder = getattr(holder, part)
    raw = inspect.getattr_static(holder, attr)
    if isinstance(raw, staticmethod):
        setattr(holder, attr, staticmethod(wrap(raw.__func__, dotted, per_rows, out, every)))
    elif isinstance(raw, classmethod):
        setattr(holder, attr, classmethod(wrap(raw.__func__, dotted, per_rows, out, every)))
    else:
        setattr(holder, attr, wrap(raw, dotted, per_rows, out, every))


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, module_name: str, install):
        self.module_name, self.install = module_name, install

    def find_spec(self, fullname, path, target=None):
        if fullname != self.module_name:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            try:
                self.install(module)
            except Exception as error:  # noqa: BLE001
                print(f"[fk calls] not installed: {type(error).__name__}: {error}", file=sys.stderr)

        spec.loader.exec_module = exec_module
        return spec


def install() -> None:
    by_module: dict[str, list] = {}
    for spec in os.environ["FK_CALLS"].split("|"):
        fields = spec.strip().split(";")
        dotted, per_rows, out = fields[:3]
        every = int(fields[3]) if len(fields) > 3 else 1
        module_name, _, qualified = dotted.partition(":")
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        by_module.setdefault(module_name, []).append((qualified, dotted, int(per_rows), out, every))

    for module_name, wanted in by_module.items():

        def go(module, wanted=wanted):
            for qualified, dotted, per_rows, out, every in wanted:
                try:
                    _install(module, qualified, dotted, per_rows, out, every)
                except Exception as error:  # noqa: BLE001 -- one target missing leaves the others
                    print(
                        f"[fk calls] {dotted} not installed: {type(error).__name__}: {error}", file=sys.stderr
                    )

        if module_name in sys.modules:
            go(sys.modules[module_name])
        else:
            sys.meta_path.insert(0, _Finder(module_name, go))
