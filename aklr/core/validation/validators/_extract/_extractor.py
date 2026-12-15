# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


from __future__ import annotations

import ctypes
import itertools
import json
import os
import re
import signal
import struct
import subprocess
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from aklr.core.common import Registrable

if TYPE_CHECKING:
    from collections.abc import Callable

    from aklr.core.contract.op import OpContract
    from aklr.core.contract.spec import KernelSpec
    from aklr.core.platform.device import DeviceTarget
    from aklr.core.runtime.builder import Runnable
    from aklr.core.validation.validators._extract._launch import KernelLaunch

__all__ = ["IsaExtractor"]


class IsaExtractor(Registrable):
    LANGUAGE: ClassVar[str]
    NEEDS_A_GPU: ClassVar[bool] = False

    def __init__(self, schema_file: str, schema_path: str, directory: str, first: str, count: str) -> None:
        self._workloads = slice(int(first), int(first) + int(count))
        self._schema_file = Path(schema_file)
        self._schema_path = schema_path
        self._directory = Path(directory)
        self._where = self._directory
        self._workspaces: set[int] = set()
        self._arch = ""
        self._uninitialized: set[str] = set()
        self._capsules = itertools.count()

    @staticmethod
    def environment(arch: str, directory: Path) -> dict[str, str]:
        return {"OMP_NUM_THREADS": "1"}

    @staticmethod
    def target(kernel: KernelSpec) -> DeviceTarget | None:
        return next((target for target in kernel.targets or () if target.arch is not None), None)

    def _install(self, schema: OpContract) -> None:
        raise NotImplementedError

    def _built(self, runnable: Runnable) -> None:
        pass

    def _launches(self, tensors: dict[str, Any], mutable: set[str]) -> list[dict[str, Any]]:
        raise NotImplementedError

    def _finish(self) -> None:
        pass

    def _launch_fields(
        self, kernel: str, isa_path: Path, launch: Callable[[], KernelLaunch]
    ) -> dict[str, Any]:
        fields: dict[str, Any] = {"kernel": kernel}
        try:
            launched = launch()
            fields |= {"launch": launched.fields(), "isa_path": str(isa_path)}
        except (ValueError, LookupError, AttributeError, TypeError, struct.error, OSError) as e:
            return fields | {"failure": f"launch: {' '.join(str(e).split())[:300]}"}
        except subprocess.CalledProcessError as e:
            return fields | {
                "failure": f"launch: {e.cmd[0]} exited {e.returncode}: {e.stderr.strip()[-300:]}"
            }
        code_object = isa_path.with_suffix(".hsaco")
        if not code_object.is_file():
            return fields
        fields["code_object_path"] = str(code_object)
        try:
            capsule = launched.capsule(
                self._where / f"capsule-{next(self._capsules)}", code_object, self._arch, self._uninitialized
            )
        except Exception as e:  # noqa: BLE001 -- a launch sanitize cannot replay is still verified
            capsule = {
                "capsule_skip_reason": f"capsule: {type(e).__name__}: {' '.join(str(e).split())[:300]}"
            }
        return fields | capsule

    def extract_workloads(self, emulated: bool = False) -> None:
        import torch

        from aklr.core.contract import locate, semantics
        from aklr.core.contract.registry import ContractRegistry
        from aklr.core.contract.spec import axes_text
        from aklr.core.runtime.builder import BuilderRegistry
        from aklr.core.validation.validators._extract._extraction import (
            MANIFEST,
            PR_SET_PDEATHSIG,
            WORKLOAD_TIMEOUT_SECONDS,
            Extraction,
        )
        from aklr.core.validation.validators._extract._index_draws import INDEX_DRAWS
        from aklr.core.validation.validators.contract_workload import ContractWorkload

        torch.set_num_threads(1)
        data = self._schema_file.read_bytes()
        package = locate.op_package_of(json.loads(data)["op_type"])
        registry = ContractRegistry(locate.op_module(package, "contract").CONTRACTS)
        schema = registry.parse_schema(data, self._schema_path)
        contract = registry.get(schema.contract_id)
        target = self.target(schema.kernel)
        self._arch = target.arch if target is not None else ""
        self._install(schema)
        drawn_on_the_gpu = self._directory / INDEX_DRAWS
        index_draws = torch.load(drawn_on_the_gpu) if drawn_on_the_gpu.is_file() else {}
        with (self._directory / MANIFEST).open("a", encoding="utf-8") as manifest:
            for workload in schema.workloads[self._workloads]:
                child = os.fork()
                if child:
                    status = os.waitpid(child, 0)[1]
                    if status:
                        ended = (
                            f"was killed by signal {os.WTERMSIG(status)}"
                            if os.WIFSIGNALED(status)
                            else f"exited {os.WEXITSTATUS(status)}"
                        )
                        failure = f"extract: the workload's extractor process {ended}"
                        if os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGALRM:
                            failure = f"extract: the workload ran for {WORKLOAD_TIMEOUT_SECONDS} s"
                        crashed = Extraction(
                            schema_path=self._schema_path,
                            axes=workload.axes,
                            arch=self._arch,
                            failure=failure,
                        )
                        manifest.write("\n" + crashed.model_dump_json() + "\n")
                        manifest.flush()
                    continue
                try:
                    ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
                    signal.alarm(WORKLOAD_TIMEOUT_SECONDS)
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    if device == "cpu":
                        torch.cuda.current_stream = lambda device=None: None
                        torch.cuda.current_device = lambda: 0
                        torch._C._cuda_getCurrentRawStream = lambda index=0: 0
                    self._where = self._directory / re.sub(r"[^\w=,.-]", "_", axes_text(workload.axes))
                    mutable = set(contract.mutable_tensors)
                    self._uninitialized = set(contract.allocated_outputs)
                    tensors: dict[str, Any] = {}
                    failure = None
                    try:
                        if emulated and device == "cpu":
                            raise RuntimeError("the emulated GPU is not available")
                        with registry.as_default():
                            drawn = ContractWorkload.of(schema, workload.axes)
                        values = drawn.draw("trial 0", device)
                        values |= {
                            name: value.to(device)
                            for name, value in index_draws.get(axes_text(workload.axes), {}).items()
                        }
                        call = drawn.assemble_call(values, device)
                        for output in contract.allocated_outputs:
                            dtype = semantics.torch_dtypes(drawn.point.dtypes[output])[0]
                            call[output] = torch.empty(
                                contract.storage_shape_of(output, drawn.point), dtype=dtype, device=device
                            )
                        tensors = {name: value for name, value in call.items() if torch.is_tensor(value)}
                        runnable = BuilderRegistry.get_instance().build(schema)
                        self._built(runnable)
                        runnable(**call)
                    except Exception as e:  # noqa: BLE001
                        message = " ".join(str(e).split())[:300]
                        failure = {"failure": f"extract: {type(e).__name__}: {message}"}
                    launched: list[dict[str, Any]] = []
                    for fields in self._launches(tensors, mutable):
                        if fields not in launched:
                            launched.append(fields)
                    if failure is not None:
                        launched.append(failure)
                    nothing = {"failure": f"extract: the call launched no {self.LANGUAGE} kernel"}
                    for fields in launched or [nothing]:
                        extraction = Extraction(
                            schema_path=self._schema_path, axes=workload.axes, arch=self._arch, **fields
                        )
                        manifest.write(extraction.model_dump_json() + "\n")
                        manifest.flush()
                except BaseException:
                    traceback.print_exc()
                    os._exit(1)
                os._exit(0)
        self._finish()
