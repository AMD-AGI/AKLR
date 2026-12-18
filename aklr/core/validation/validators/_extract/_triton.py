# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from aklr.core.validation.validators._extract._extractor import IsaExtractor
from aklr.core.validation.validators._extract._launch import KernelLaunch

if TYPE_CHECKING:
    from collections.abc import Iterator

    from aklr.core.contract.op import OpContract
    from aklr.core.runtime.builder import Runnable

__all__ = ["TritonIsaExtractor"]

_SCRATCH = ("global_scratch", "profile_scratch")


def _runtime_values(values: Any, types: Any) -> Iterator[Any]:
    for value, kind in zip(values, types, strict=True):
        if isinstance(kind, tuple):
            yield from _runtime_values(value, kind)
        elif kind != "constexpr":
            yield value


class TritonIsaExtractor(IsaExtractor, name="triton"):
    LANGUAGE = "Triton"
    CAPTURE_ONLY = True

    def __init__(self, schema_file: str, schema_path: str, directory: str, first: str, count: str) -> None:
        super().__init__(schema_file, schema_path, directory, first, count)
        self._recorded: list[tuple[Any, list[int], tuple[Any, ...]]] = []

    def _install(self, schema: OpContract) -> None:
        from aklr.core import aot

        self._backend = aot.AOTBackend.resolve("triton")
        self._target = self._backend.target_for(self._arch)

    def _built(self, runnable: Runnable) -> None:
        import torch
        from triton.runtime import driver
        from triton.runtime.jit import JITFunction

        if torch.cuda.is_available() and driver.active.get_current_target() != self._target:
            raise ValueError(f"the active Triton target differs from {self._target}")

        def record(fn, *args, grid, warmup, **kwargs):
            for hook in fn.pre_run_hooks:
                hook(*args, **kwargs)
            source, options, bound = self._backend.bind(self._target, fn, *args, **kwargs)
            kernel = self._backend.compile_source(self._target, source, options)
            if not warmup:
                dims = list(grid(bound) if callable(grid) else grid)
                if not 1 <= len(dims) <= 3:
                    raise ValueError(f"invalid Triton grid: {dims}")
                dims.extend([1] * (3 - len(dims)))
                self._recorded.append((kernel, dims, tuple(bound.values())))
            return kernel

        JITFunction.run = record

    def _launches(self, tensors: dict[str, Any], mutable: set[str]) -> list[dict[str, Any]]:
        launches = []
        for kernel, grid, args in self._recorded:
            isa = kernel.asm["amdgcn"]
            isa_path = self._directory / f"{kernel.hash}.s"
            if not isa_path.is_file():
                built = kernel.asm.get("hsaco") or kernel.asm.get("cubin")
                if isinstance(built, (bytes, bytearray)):
                    isa_path.with_suffix(".hsaco").write_bytes(built)
                partial = isa_path.with_suffix(".tmp")
                partial.write_text(isa, encoding="utf-8")
                partial.replace(isa_path)
            launches.append(
                self._launch_fields(
                    kernel.name,
                    isa_path,
                    lambda kernel=kernel, grid=grid, args=args, isa=isa: self._launch(
                        kernel, grid, args, isa, tensors, mutable
                    ),
                )
            )
        return launches

    def _launch(
        self,
        kernel: Any,
        grid: list[int],
        args: tuple[Any, ...],
        isa: str,
        tensors: dict[str, Any],
        mutable: set[str],
    ) -> KernelLaunch:
        metadata = kernel.metadata
        warp_size = getattr(metadata, "warp_size", None) or metadata.target.warp_size
        launch = KernelLaunch(
            isa,
            kernel.name,
            grid,
            [metadata.num_warps * warp_size, 1, 1],
            metadata.shared,
            tensors,
            mutable,
            self._workspaces,
        )
        values = list(_runtime_values(args, kernel.src.signature.values()))
        if len(launch.explicit) != len(values) + len(_SCRATCH):
            raise ValueError(
                f"{len(launch.explicit)} kernel arguments for {len(values)} values and {len(_SCRATCH)} scratch buffers"
            )
        for (offset, width, kind), value in zip(launch.explicit, values):
            if kind == "global_buffer" and hasattr(value, "data_ptr"):
                launch.tensor(offset, value)
            elif kind == "global_buffer" and value is None:
                continue
            elif kind == "by_value" and isinstance(value, (bool, int, float)):
                launch.value(offset, width, value)
            else:
                raise ValueError(f"a {width}-byte {kind} kernel argument for {type(value).__name__}")
        for (offset, _, _), name in zip(launch.explicit[len(values) :], _SCRATCH, strict=True):
            if n_bytes := getattr(metadata, f"{name}_size", 0) * math.prod(grid):
                launch.buffer(offset, name, n_bytes)
        return launch
