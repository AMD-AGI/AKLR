# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compiles ahead, for one GPU target and on a machine without it, what a kernel and its Baseline
would compile at their first calls on that GPU."""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from aklr.core.platform.device import DeviceTarget

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

    from triton.compiler import ASTSource, CompiledKernel

    from aklr.core.aot.hip import _HipBuilder
    from aklr.core.contract.op import OpContract

__all__ = ["Compiler"]


class Compiler:
    """The ahead-of-time compiles for ``target``, one of :attr:`TARGETS`, each with its device name and number
    of compute units."""

    TARGETS: ClassVar[dict[DeviceTarget, tuple[str, int]]] = {
        DeviceTarget.from_names("gfx950", "MI355X"): ("AMD Instinct MI355X", 256)
    }

    def __init__(self, target: DeviceTarget) -> None:
        if target not in self.TARGETS:
            supported = ", ".join(map(str, self.TARGETS))
            raise ValueError(f"no ahead-of-time compile for {target}: only for {supported}")
        self.target = target
        self.device_name, self.cu_num = self.TARGETS[target]

    def flydsl_replay_env(self, threads: int) -> dict[str, str]:
        """The environment, from aiter's ``replay_env``, a process starts with to replay the target's first
        calls under :meth:`flydsl_replay`, with ``threads`` OpenMP threads."""
        from aiter.aot.flydsl.common import replay_env

        return replay_env(self.target.arch) | {"OMP_NUM_THREADS": str(threads), "CU_NUM": str(self.cu_num)}

    @contextmanager
    def flydsl_replay(self) -> Iterator[None]:
        """aiter's FlyDSL AOT dry run of the target, its Python ops included: FlyDSL launches compile into
        FlyDSL's cache as on the target; ``RuntimeError`` unless the process started with
        :meth:`flydsl_replay_env`."""
        from aiter.aot.flydsl.common import check_replay_process
        from aiter.aot.flydsl.dry_run import dry_run

        check_replay_process(self.target.arch)
        with dry_run(self.target.arch, self.cu_num, self.device_name, python_ops=True):
            yield

    @cached_property
    def _hip(self) -> _HipBuilder:
        from aklr.core.aot.hip import _HipBuilder

        return _HipBuilder()

    def hip_package(self, schema: OpContract) -> str | None:
        """The torch extension a HIP kernel builds into, schemas of one package building once; None
        for a kernel in another language."""
        return self._hip.package_and_build_path(schema)[0] if self._hip.can_build(schema) else None

    def compile_hip(self, schema: OpContract) -> Path:
        """Builds a HIP kernel's library where :class:`HipBuilder` on the target loads it; its path."""
        from aklr.core.jit import hip_extension

        if schema.kernel is None or not self._hip.can_build(schema):
            raise ValueError(f"{schema.name} is not a hip kernel")
        if not DeviceTarget.matches_target(self.target, schema.kernel.targets):
            targets = ", ".join(map(str, schema.kernel.targets))
            raise ValueError(f"{schema.name} is for {targets}, not {self.target}")
        package, build_path = self._hip.package_and_build_path(schema)
        sources = {source.path: source.content for source in schema.kernel.sources}
        return hip_extension.load_library(package, sources, build_path, self.target.arch)

    def compile_triton(
        self, source: ASTSource, *, options: Mapping[str, object] | None = None
    ) -> CompiledKernel:
        """Compiles a Triton kernel's ``source``, its signature, constexprs and specialization, with the compile
        ``options`` (``num_warps``, ``num_stages``, ...) by :func:`triton.compile` for the target, into Triton's
        cache where its first call with them on the target finds it; the compiled kernel, not loaded."""
        import triton
        from triton.backends.compiler import GPUTarget

        arch = (options or {}).get("arch") or triton.knobs.runtime.override_arch or self.target.arch
        if arch != self.target.arch:
            raise ValueError(f"no ahead-of-time compile for {arch}: only for {self.target.arch}")
        return triton.compile(source, target=GPUTarget("hip", self.target.arch, 64), options=options)

    def aiter_modules(self, schemas: Iterable[OpContract]) -> list[str]:
        """The aiter jit modules the Baselines of ``schemas`` build at their first calls (each
        Baseline's ``aiter_modules``, heaviest first, then on one rank its ``single_rank_aiter_modules``),
        each once: by the earliest place a Baseline declares it."""
        rank: dict[str, int] = {}
        for schema in schemas:
            modules = getattr(schema.baseline, "aiter_modules", ())
            single_rank = getattr(schema.baseline, "single_rank_aiter_modules", ())
            if single_rank and schema.ranks_at(schema.point(schema.workloads[0].axes)) == 1:
                modules = (*modules, *single_rank)
            for index, module in enumerate(modules):
                rank[module] = min(index, rank.get(module, index))
        return sorted(rank, key=rank.__getitem__)

    def compile_aiter_module(self, name: str) -> Path:
        """Builds aiter's jit module ``name`` as its first call would, with aiter's own build
        arguments (``jit/optCompilerConfig.json``), unless aiter's jit dir has it; the library's path,
        ``RuntimeError`` if the build leaves none. aiter builds for the archs ``GPU_ARCHS`` names, fixed
        at its import: ``ValueError``, before importing aiter, unless that is the target's."""
        if os.environ.get("GPU_ARCHS") != self.target.arch:
            raise ValueError(f"GPU_ARCHS is {os.environ.get('GPU_ARCHS')}, not {self.target.arch}")
        from aiter.jit import core

        library = Path(core.get_user_jit_dir(), f"{name}{core.JIT_LIB_EXT}")
        if library.is_file():
            return library
        args = core.get_args_of_build(name)
        if not args["srcs"]:
            raise ValueError(f"aiter's optCompilerConfig.json has no module {name}")
        core.build_module(
            md_name=name,
            srcs=args["srcs"],
            flags_extra_cc=args["flags_extra_cc"],
            flags_extra_hip=args["flags_extra_hip"],
            flags_extra_hip_per_source=args.get("flags_extra_hip_per_source", {}),
            blob_gen_cmd=args["blob_gen_cmd"],
            extra_include=args["extra_include"],
            extra_ldflags=args["extra_ldflags"],
            verbose=args["verbose"],
            is_python_module=args["is_python_module"],
            is_standalone=args["is_standalone"],
            torch_exclude=args["torch_exclude"],
            third_party=args.get("third_party", []),
            hipify=args.get("hipify", False),
        )
        if not library.is_file():
            raise RuntimeError(f"aiter built {name} but no {library}")
        return library

    def mega_moe_command(self, schema: OpContract, axes: Mapping[str, int]) -> tuple[str, ...]:
        """The command that compiles, by aiter's MegaMoE AOT, the kernels the Baseline of ``schema``
        calls at its workload of var ``axes``, at the ``max_tokens_per_rank`` and ``quant`` it builds
        aiter's MegaMoE with; ``ValueError`` for another Baseline or on other than the 8 ranks of
        aiter's MegaMoE profiles."""
        baseline = schema.baseline
        point = schema.point(axes)
        ranks = schema.ranks_at(point)
        if not hasattr(baseline, "max_tokens_per_rank") or ranks != 8:
            raise ValueError(
                f"{schema.contract_id} on {ranks} ranks: aiter's MegaMoE AOT compiles only aiter's MegaMoE on 8 ranks"
            )
        scalars = next(w for w in schema.workloads if w.axes == axes).scalars
        command = (sys.executable, "-m", "aiter.aot.flydsl.mega_moe", "--world-size", str(ranks))
        command += ("--experts-per-rank", str(point.axes["n_experts"]), "--topk", str(point.axes["topk"]))
        command += ("--model-dim", str(point.axes["model_dim"]), "--inter-dim", str(point.axes["inter_dim"]))
        command += ("--swiglu-limit", str(float(scalars["swiglu_limit"])))
        return (*command, "--mtpr", str(baseline.max_tokens_per_rank), "--quant", baseline.quant)
