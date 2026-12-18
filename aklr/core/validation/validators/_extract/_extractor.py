# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


from __future__ import annotations

import ctypes
import itertools
import os
import re
import signal
import struct
import subprocess
import traceback
import weakref
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from aklr.core.common import Registrable

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from aklr.core.contract.op import OpContract
    from aklr.core.contract.spec import KernelSpec, WorkloadSpec
    from aklr.core.platform.device import DeviceTarget
    from aklr.core.runtime.builder import Runnable
    from aklr.core.validation.validators._extract._launch import KernelLaunch
    from aklr.core.validation.validators.bench._measure._contract_workload import ContractWorkload

__all__ = ["IsaExtractor"]


class IsaExtractor(Registrable):
    LANGUAGE: ClassVar[str]
    DEVICE_LAUNCH: ClassVar[bool] = False
    CAPTURE_ONLY: ClassVar[bool] = False

    @classmethod
    def requires_device(cls, schema: OpContract, workloads: Sequence[WorkloadSpec]) -> bool:
        if cls.DEVICE_LAUNCH:
            return True
        for workload in workloads:
            point = schema.point_with_contract_id(workload.axes, schema.contract_id)
            if any(point.dtypes[name] in ("int32", "uint32") for name in schema.distributions_at(point)):
                return True
        return False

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
        self._pending: dict[str, Callable[[], None]] = {}
        self._device_inputs: set[str] = set()
        self._pointer_ranges: dict[int, int] = {}
        self._empty_storage: weakref.WeakSet[Any] = weakref.WeakSet()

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
        fields: dict[str, Any] = {"kernel": kernel, "isa_path": str(isa_path)}
        code_object = isa_path.with_suffix(".hsaco")
        try:
            launched = launch()
            fields["launch"] = launched.fields(self._pending)
        except (ValueError, LookupError, AttributeError, TypeError, struct.error, OSError) as e:
            fields["failure"] = f"launch: {' '.join(str(e).split())[:300]}"
        except subprocess.CalledProcessError as e:
            fields["failure"] = f"launch: {e.cmd[0]} exited {e.returncode}: {e.stderr.strip()[-300:]}"
        if not code_object.is_file():
            return fields
        fields["code_object_path"] = str(code_object)
        if "failure" in fields:
            return fields
        try:
            capsule = launched.capsule(
                self._where / f"capsule-{next(self._capsules)}",
                code_object,
                self._arch,
                self._uninitialized,
                self._pending,
                self._device_inputs,
                self._empty_storage,
            )
        except Exception as e:  # noqa: BLE001 -- a launch sanitize cannot replay is still verified
            capsule = {
                "capsule_skip_reason": f"capsule: {type(e).__name__}: {' '.join(str(e).split())[:300]}"
            }
        return fields | capsule

    def _invoke(self, workload: ContractWorkload, device: str, tensors: dict[str, Any]) -> None:
        import torch

        ranges = self._pointer_ranges
        empty = self._empty_storage

        class Capture(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                result = func(*args, **(kwargs or {}))
                if func is torch.Tensor.data_ptr:
                    storage = args[0].untyped_storage()
                    start = storage.data_ptr()
                    ranges[start] = start + storage.nbytes()
                elif func in (torch.empty, torch.empty_like, torch.empty_strided):
                    empty.add(result.untyped_storage())
                elif (
                    empty
                    and torch.is_tensor(result)
                    and (
                        (kwargs or {}).get("out") is result
                        or func.__name__.endswith("_")
                        and not func.__name__.startswith("__")
                    )
                ):
                    empty.discard(result.untyped_storage())
                elif func is torch.Tensor.__setitem__:
                    empty.discard(args[0].untyped_storage())
                return result

        with Capture():
            self._invoke_with_inputs(workload, device, tensors)

    def _invoke_with_inputs(self, workload: ContractWorkload, device: str, tensors: dict[str, Any]) -> None:
        import torch

        from aklr.core.contract import semantics

        if not self.CAPTURE_ONLY:
            return self._call(workload, device, tensors)

        contract, point = workload.contract, workload.point
        metadata = {}
        for name in workload.distributions:
            dtype = semantics.torch_dtypes(point.dtypes[name])[0]
            if dtype.is_floating_point and not contract.inputs[name].mutable:
                metadata[name] = workload.meta_input(name)
        if not metadata:
            return self._call(workload, device, tensors)

        def draw(name: str) -> None:
            one = replace(workload, distributions={name: workload.distributions[name]})
            values = semantics.stored_inputs(workload.schema_json, one.draw("trial 0", device), device=device)
            source = values[name]
            target = tensors[name]
            size = source.untyped_storage().nbytes() // source.element_size()
            target.as_strided((size,), (1,), 0).copy_(source.as_strided((size,), (1,), 0))
            del self._pending[name]

        stored = semantics.stored_inputs(workload.schema_json, metadata, device="meta")
        tensors.update(workload.allocate_views(stored, device))
        for name in metadata:
            self._pending[name] = lambda name=name: draw(name)
        for fact in contract.layout_variants.by_name[point.layout_variant_name].detect_facts:
            fact.location.set_on_tensor(tensors, fact.name, fact.expected_value)
        remaining = {name: spec for name, spec in workload.distributions.items() if name not in metadata}
        names = {tensor.untyped_storage(): name for name, tensor in tensors.items()}
        pending = self._pending

        def read(value: Any) -> None:
            if isinstance(value, (list, tuple, dict)):
                for item in value.values() if isinstance(value, dict) else value:
                    read(item)
            elif torch.is_tensor(value) and (name := names.get(value.untyped_storage())) in pending:
                pending[name]()

        class DrawOnRead(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                if func in (torch.as_strided, torch.Tensor.as_strided):
                    offset = args[3] if len(args) > 3 else (kwargs or {}).get("storage_offset")
                    if offset is None:
                        return func(*args, **(kwargs or {}))
                if func is torch.Tensor.contiguous and args[0].is_contiguous(**(kwargs or {})):
                    return func(*args, **(kwargs or {}))
                if pending and func not in (
                    torch.Tensor.view,
                    torch.Tensor.data_ptr,
                    torch.Tensor.numel,
                    torch.Tensor.shape.__get__,
                    torch.Tensor.stride,
                    torch.Tensor.dtype.__get__,
                    torch.Tensor.device.__get__,
                    torch.Tensor.is_cuda.__get__,
                    torch.Tensor.is_contiguous,
                    torch.Tensor.storage_offset,
                    torch.Tensor.dim,
                    torch.Tensor.size,
                    torch.Tensor.element_size,
                ):
                    read(args)
                    read(kwargs)
                return func(*args, **(kwargs or {}))

        with DrawOnRead():
            self._call(replace(workload, distributions=remaining), device, tensors)

    def _call(self, workload: ContractWorkload, device: str, tensors: dict[str, Any]) -> None:
        import torch

        from aklr.core.contract import semantics
        from aklr.core.runtime.builder import BuilderRegistry

        call = workload.assemble_call(workload.draw("trial 0", device), device)
        call.update(tensors)
        contract, point = workload.contract, workload.point
        for name in contract.allocated_outputs:
            dtype = semantics.torch_dtypes(point.dtypes[name])[0]
            call[name] = torch.empty(contract.storage_shape_of(name, point), dtype=dtype, device=device)
        tensors.update((name, value) for name, value in call.items() if torch.is_tensor(value))
        runnable = BuilderRegistry.get_instance().build(workload.schema)
        self._built(runnable)
        runnable(**call)

    def extract_workloads(
        self, *, emulated: bool = False, indices: list[int] | None = None, device_rng: bool = False
    ) -> None:
        import torch

        from aklr.core.contract.registry import ContractRegistry
        from aklr.core.contract.spec import axes_text
        from aklr.core.validation.validators._extract._extraction import (
            MANIFEST,
            PR_SET_PDEATHSIG,
            WORKLOAD_TIMEOUT_SECONDS,
            Extraction,
        )
        from aklr.core.validation.validators.bench._measure._contract_workload import ContractWorkload

        torch.set_num_threads(1)
        schema = ContractRegistry.default().parse_schema(self._schema_file.read_bytes(), self._schema_path)
        target = self.target(schema.kernel)
        self._arch = target.arch if target is not None else ""
        self._install(schema)
        with (self._directory / MANIFEST).open("a", encoding="utf-8") as manifest:
            workloads = (
                schema.workloads[self._workloads]
                if indices is None
                else [schema.workloads[i] for i in indices]
            )
            for workload in workloads:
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
                            emulated=emulated,
                            failure=failure,
                        )
                        manifest.write("\n" + crashed.model_dump_json() + "\n")
                        manifest.flush()
                    continue
                try:
                    ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
                    signal.alarm(WORKLOAD_TIMEOUT_SECONDS)
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    contract = ContractRegistry.default().get(schema.contract_id)
                    self._where = self._directory / re.sub(r"[^\w=,.-]", "_", axes_text(workload.axes))
                    mutable = set(contract.mutable_tensors)
                    self._uninitialized = set(contract.allocated_outputs)
                    tensors: dict[str, Any] = {}
                    failure = None
                    try:
                        if emulated and device == "cpu":
                            raise RuntimeError("the emulated GPU is not available")
                        drawn = ContractWorkload.of(schema, workload.axes)
                        if device_rng and device == "cpu":
                            self._device_inputs.update(drawn.distributions)
                        self._invoke(drawn, device, tensors)
                    except Exception as e:  # noqa: BLE001
                        message = " ".join(str(e).split())[:300]
                        needs_runtime = device == "cpu" and any(
                            frame.f_globals.get("__name__", "").startswith("torch.cuda")
                            for frame, _ in traceback.walk_tb(e.__traceback__)
                        )
                        failure = {
                            "failure": f"extract: {type(e).__name__}: {message}",
                            "needs_runtime": needs_runtime,
                        }
                    launched: list[dict[str, Any]] = []
                    for fields in self._launches(tensors, mutable):
                        if fields not in launched:
                            launched.append(fields)
                    if failure is not None:
                        launched.append(failure)
                    nothing = {"failure": f"extract: the call launched no {self.LANGUAGE} kernel"}
                    for fields in launched or [nothing]:
                        extraction = Extraction(
                            schema_path=self._schema_path,
                            axes=workload.axes,
                            arch=self._arch,
                            emulated=emulated,
                            **fields,
                        )
                        manifest.write(extraction.model_dump_json() + "\n")
                        manifest.flush()
                except BaseException:
                    traceback.print_exc()
                    os._exit(1)
                os._exit(0)
        self._finish()
