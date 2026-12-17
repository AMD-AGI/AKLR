# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The base classes of an op's baseline: the baseline code each op writes, what the engine runs
without AKLR, and the profile that times one call, the kernel's and the baseline's the one way.
A baseline holds no contract: the contract calls it and passes in what it needs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    from torch import Tensor

    from aklr.core.contract.op import OpContract

__all__ = ["GRAPH_BUDGET_MILLISECONDS", "DistOpBaseline", "OpBaseline"]

# a CUDA graph's replays per reading fill about this long
GRAPH_BUDGET_MILLISECONDS = 20.0


class OpBaseline(ABC):
    # the aiter jit modules (aiter's jit/optCompilerConfig.json) its calls build at their first call on a GPU,
    # heaviest first: what aot_modules names by default
    aiter_modules: ClassVar[tuple[str, ...]] = ()

    # A native entry that requires a live GPU can still declare its build dependencies.
    aot_replay_unavailable: ClassVar[str | None] = None

    def aot_modules(self, schema: OpContract, ranks: int) -> Sequence[str]:
        """The aiter jit modules its calls on ``ranks`` build at their first call on a GPU, heaviest first,
        which a CPU compiles ahead (aiter's dry run answers a C++ op with its fake and builds nothing):
        ``aiter_modules`` by default."""
        return self.aiter_modules

    def aot_commands(
        self, schema: OpContract, axes: Mapping[str, int], ranks: int
    ) -> Sequence[tuple[str, ...]]:
        """The commands that compile ahead, on a CPU, the kernels its calls at the workload of var ``axes`` on
        ``ranks`` compile at their first call on a GPU, each into FlyDSL's runtime cache
        (``FLYDSL_RUNTIME_CACHE_DIR``). Each command must accept ``--check`` to verify a fresh replay. None by default."""
        return ()

    def setup(self) -> None:  # noqa: B027 - optional
        """Before a process's first call: what the calls take for granted beyond their arguments,
        set up as the engine does before its first (mega_moe's mori heap). Nothing by default."""

    def teardown(self) -> None:  # noqa: B027 - optional
        """After a process's last call: undoes ``setup``."""

    @abstractmethod
    def baseline(self, **call: Any) -> Mapping[str, Tensor]:
        """The outputs, by name, of what the engine runs without AKLR on the kernel's call ``call``;
        the mutable inputs it writes are read from ``call``."""

    def profile(self, fn: Callable[[], object]) -> float:
        """Milliseconds of one call of ``fn`` in a CUDA graph, its cache flushes taken out."""
        from aklr.core.utils.testing import bench_cudagraph

        return bench_cudagraph(fn, rep=GRAPH_BUDGET_MILLISECONDS)


class DistOpBaseline(OpBaseline):
    """An op that ranks call together. ``baseline`` runs in each rank's process on that rank's
    call, ``setup`` once the process is in torch.distributed's default group."""

    def profile(self, fn: Callable[[], object]) -> float:
        """Every rank starts each call of ``fn`` together; the slowest rank's milliseconds."""
        import torch.distributed as dist

        from aklr.core.utils.testing import bench_cudagraph

        return bench_cudagraph(fn, rep=GRAPH_BUDGET_MILLISECONDS, group=dist.group.WORLD)
