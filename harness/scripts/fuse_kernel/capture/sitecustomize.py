"""Capture an AKLR op's served inputs in a running server, for `opcheck --inputs`: put this directory first on the
server's PYTHONPATH and set

    FK_CAPTURE="<regular expression on contract ids>;<calls kept a point>;<output directory>[;<every k-th call>]"

Every process that imports AKLR's dispatcher then saves, for each point (the axes of a call), calls of the matching
ops, every k-th one (7 unless given: a point's first calls are a step's first layers, which route apart from the
rest) until <calls kept a point> are kept: {"contract", "axes", "call"} with every tensor up to FK_CAPTURE_MAX_MB (64) copied to the host and
larger ones (weights) left as None, one file a call; a tensor an earlier file holds (a weight's scales) is named
there, not copied again (`fuse_kernel.records.load` puts it back). Only eager calls
reach Python: a server replaying CUDA graphs calls the op once a point inside the capture (skipped here) and never
again, so serve the capture run without graphs (SGLang `--disable-cuda-graph`, vLLM `--enforce-eager`): its step
times are no number, its inputs are serving's (the experts a request's tokens route to, the lengths it reads).
Nothing in aklr/core changes; the hook wraps `KernelDispatcher.dispatch` and `serving` once that module is imported
(a provider's selector only asks `serving` where AKLR falls back).
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import os
import sys

_TARGET = "aklr.core.runtime.dispatch._dispatcher"


def fingerprint(tensor) -> tuple:
    """A tensor's address, shape and type, and checksums of its bytes: a weight is the same tensor call after call,
    while an activation buffer the allocator hands out again at one address holds other bytes."""
    import torch

    raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
    probe = raw[:: max(raw.numel() // (1 << 20), 1)].to(torch.int64)
    place = torch.arange(1, probe.numel() + 1, device=probe.device, dtype=torch.int64)
    return (
        tensor.data_ptr(),
        tuple(tensor.shape),
        str(tensor.dtype),
        int(raw.sum(dtype=torch.int64)),
        int((probe * place).sum()),
    )


def saved_call(call: dict, file: str, stored: dict, limit: int) -> tuple[dict, dict]:
    """The call as a record keeps it, and the tensors it adds to `stored` once its file is written: one over `limit`
    bytes is None (a MoE's experts are GBs a call), one an earlier record holds is `{"same_as": [file, name]}`
    (a weight's scales: Qwen3.8-Flash-Next kept 46 copies, 4.4 GB), any other is copied to the host."""
    import torch

    out, new = {}, {}
    for name, value in call.items():
        if not torch.is_tensor(value):
            out[name] = value
        elif value.numel() * value.element_size() > limit:
            out[name] = None
        else:
            key = fingerprint(value)
            if key in stored:
                out[name] = {"same_as": list(stored[key])}
            elif key in new:  # one tensor under two names in a call
                out[name] = {"same_as": [file, new[key]]}
            else:
                new[key] = name
                out[name] = value.detach().to("cpu", copy=True)
    return out, {key: (file, name) for key, name in new.items()}


def _install(module) -> None:
    import json
    import re
    from collections import Counter
    from pathlib import Path

    import torch

    from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator

    fields = os.environ["FK_CAPTURE"].split(";")
    pattern, per_point, out = fields[:3]
    # every k-th call of a point: a point's first calls are a step's first layers (one model's first MoE layers route
    # apart from the rest: the experts they hit read 43% over what the trace allows)
    every = int(fields[3]) if len(fields) > 3 else 7
    calls: Counter = Counter()
    limit = int(os.environ.get("FK_CAPTURE_MAX_MB", "64")) << 20  # a tensor above this is not saved
    wanted, per_point, out = re.compile(pattern), int(per_point), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    seen: Counter = Counter()
    stored: dict = {}  # tensors a written record holds: later calls name it
    keyers = {}

    def key_of(self, call):
        """The call's key; a dispatcher with no table (none of the op's files measured: every call `not_measured`,
        a router_experts op of one model) still takes calls: key them by the contract's own codec."""
        if self.table is not None:
            return self.table.lookup(call)[0]
        fn = keyers.get(id(self.contract))
        if fn is None:
            device = next((v.device for v in call.values() if torch.is_tensor(v) and v.is_cuda), None)
            fn = keyers[id(self.contract)] = FastKeyFnGenerator(
                FastKeyCodec.from_contract(self.contract), device
            ).generate()
        return fn(call)

    def record(self, call):
        try:
            if wanted.search(str(self.contract.contract_id)) and not torch.cuda.is_current_stream_capturing():
                key = key_of(self, call)
                if key is not None:
                    axes = dict(FastKeyCodec.from_contract(self.contract).to_point(key).axes)
                    tag = (str(self.contract.contract_id), json.dumps(axes, sort_keys=True, default=str))
                    calls[tag] += 1
                    if seen[tag] < per_point and (calls[tag] - 1) % every == 0:
                        seen[tag] += 1
                        # weights stay behind (a MoE call's experts are GBs: 2.7 GB a call, 726 GB for one run):
                        # the routing, the lengths and the activations are what a served input changes; opcheck
                        # draws the rest from the contract's sampler
                        name = re.sub(r"\W", "_", str(self.contract.contract_id))
                        file = f"{name}.{os.getpid()}.{sum(seen.values())}.pt"
                        saved, held = saved_call(call, file, stored, limit)
                        torch.save(
                            {"contract": str(self.contract.contract_id), "axes": axes, "call": saved},
                            out / file,
                        )
                        stored.update(held)
        except Exception as error:  # noqa: BLE001 -- a capture never breaks the server
            print(f"[fk capture] {type(error).__name__}: {error}", file=sys.stderr)

    # dispatch serves a call; serving asks first and is all a provider's selector calls on a point AKLR does not
    # serve (offer() falls back without dispatching): the points a coverage audit is about
    for method in ("dispatch", "serving"):
        original = getattr(module.KernelDispatcher, method)

        def wrapped(self, call, _original=original):
            record(self, call)
            return _original(self, call)

        setattr(module.KernelDispatcher, method, wrapped)


class _Finder(importlib.abc.MetaPathFinder):
    """Wraps the dispatcher's loader so the hook goes in right after the module runs."""

    def find_spec(self, fullname, path, target=None):
        if fullname != _TARGET:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        loader = spec.loader
        run = loader.exec_module

        def exec_module(module):
            run(module)
            _install(module)

        loader.exec_module = exec_module
        return spec


if os.environ.get("FK_CAPTURE"):
    sys.meta_path.insert(0, _Finder())

if os.environ.get("FK_CALLS"):  # a framework function's served calls, not an AKLR op's (fk_calls.py)
    import fk_calls

    fk_calls.install()

if os.environ.get("FK_ROUTES"):  # served routing, in or out of graphs (fk_routes.py)
    import fk_routes

    fk_routes.install()
