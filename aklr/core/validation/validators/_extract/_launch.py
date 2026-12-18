# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


from __future__ import annotations

import json
import math
import re
import struct
from typing import TYPE_CHECKING, Any, ClassVar, Final

if TYPE_CHECKING:
    from collections.abc import Callable, Collection
    from pathlib import Path

__all__ = ["CAPSULE_LIMIT_BYTES", "KernelLaunch", "allocations", "kernel_arguments"]

CAPSULE_LIMIT_BYTES: Final = 256 << 20

_KERNARG: Final = re.compile(
    r"\.offset:\s+(\d+)\n\s+\.size:\s+(\d+)\n(?:\s+\.type_name:[^\n]*\n)?\s+\.value_kind:\s+(\w+)"
)
_CONTENTS_LIMIT: Final = 1 << 16


def _metadata(isa: str, kernel: str) -> str:
    entries = [
        entry
        for entry in re.split(r"\n  - ", isa[isa.index("amdhsa.kernels:") :])[1:]
        if re.search(rf"\n    \.name:\s+{re.escape(kernel)}\n", "\n    " + entry)
    ]
    if len(entries) != 1:
        raise ValueError(f"{len(entries)} kernels named {kernel} in the ISA's metadata")
    return entries[0]


def kernel_arguments(isa: str, kernel: str) -> list[tuple[int, int, str]]:
    return [(int(offset), int(size), kind) for offset, size, kind in _KERNARG.findall(_metadata(isa, kernel))]


def allocations() -> list[tuple[int, int]]:
    import torch

    if not torch.cuda.is_initialized():
        return []
    return [
        (block["address"], block["address"] + (block.get("requested_size") or block["size"]))
        for segment in torch.cuda.memory_snapshot()
        for block in segment["blocks"]
        if block["state"] == "active_allocated"
    ]


class KernelLaunch:
    _DTYPES: ClassVar[dict[str, str]] = {
        "bfloat16": "bf16",
        "float16": "f16",
        "float32": "f32",
        "float64": "f64",
        "float8_e4m3fn": "e4m3",
        "float8_e4m3fnuz": "e4m3",
        "float8_e5m2": "e5m2",
        "float8_e5m2fnuz": "e5m2",
        "bool": "u8",
        "int8": "i8",
        "uint8": "u8",
        "int16": "i16",
        "uint16": "i16",
        "int32": "i32",
        "uint32": "i32",
        "int64": "i64",
        "uint64": "i64",
    }

    def __init__(
        self,
        isa: str,
        kernel: str,
        grid: list[int],
        block: list[int],
        dynamic_shared_bytes: int,
        tensors: dict[str, Any],
        mutable: set[str],
        workspaces: set[int],
        allocated: list[tuple[int, int]] | None = None,
    ) -> None:
        metadata = _metadata(isa, kernel)
        kernargs = kernel_arguments(isa, kernel)
        size = int(re.search(r"\.kernarg_segment_size:\s+(\d+)", metadata)[1])
        self.data = bytearray(-(-size // 64) * 64)
        self.explicit = [k for k in kernargs if not k[2].startswith("hidden_")]
        self._kernel, self._grid, self._block = kernel, grid, block
        self._dynamic_shared_bytes = dynamic_shared_bytes
        self._tensors, self._mutable, self._workspaces = tensors, mutable, workspaces
        self._arrays: dict[str, dict[str, Any]] = {}
        self._extents: dict[str, int] = {}
        self._sources: dict[str, tuple[Any, int]] = {}
        self._owners: dict[str, str] = {}
        self._fresh: set[int] = set()
        self._pointers: dict[int, str] = {}
        self._scratch: dict[str, tuple[int, int, int]] = {}
        self._expired: set[str] = set()
        self._unnamed: dict[int, str] = {}
        self._live: list[Any] | None = None
        self._blocks = allocated
        counts = dict(zip("xyz", grid, strict=True))
        sizes = dict(zip("xyz", block, strict=True))
        for offset, width, kind in kernargs:
            value = None
            if kind.startswith("hidden_block_count_"):
                value = counts[kind[-1]]
            elif kind.startswith("hidden_group_size_"):
                value = sizes[kind[-1]]
            elif kind == "hidden_grid_dims":
                value = 3
            elif kind == "hidden_dynamic_lds_size":
                value = dynamic_shared_bytes
            if value is not None:
                self.data[offset : offset + width] = value.to_bytes(width, "little")

    def tensor(self, offset: int, tensor: Any) -> None:
        known = next((n for n, t in self._tensors.items() if t.data_ptr() == tensor.data_ptr()), None)
        array = known or self._unnamed_array(tensor.data_ptr(), offset)
        owner = known or next(
            (n for n, t in self._tensors.items() if t.untyped_storage() is tensor.untyped_storage()), None
        )
        if owner is not None:
            self._owners[array] = owner
        elif tensor.data_ptr() not in self._workspaces:
            self._fresh.add(tensor.data_ptr())
        dtype = self._DTYPES.get(str(tensor.dtype).removeprefix("torch."))
        if dtype is None:
            raise ValueError(f"array `{array}` is {tensor.dtype}, which has no verify dtype")
        shape = (
            list(tensor.shape)
            if tensor.is_contiguous()
            else [1 + sum((n - 1) * step for n, step in zip(tensor.shape, tensor.stride(), strict=True))]
        )
        if known is not None and tensor.nbytes < self._tensors[known].nbytes:
            storage = tensor.untyped_storage()
            available = storage.nbytes() // tensor.element_size() - tensor.storage_offset()
            if available > math.prod(shape):
                shape = [available]
        self._add_array(
            {
                "name": array,
                "kind": "out"
                if owner in self._mutable or (owner or tensor.data_ptr()) in self._fresh
                else "in",
                "dtype": dtype,
                "shape": shape,
            }
        )
        words = math.prod(shape)
        self._extents[array] = words * tensor.element_size()
        if owner is not None or tensor.data_ptr() not in self._workspaces:
            self._sources[array] = (tensor, words)
        self._pointers[offset] = array
        struct.pack_into("<Q", self.data, offset, tensor.data_ptr())

    def bind_addresses(self, n_bytes: int) -> None:
        for offset, width, kind in self.explicit:
            if kind == "global_buffer":
                address = struct.unpack_from("<Q", self.data, offset)[0]
                if address and not self.address(offset, address):
                    raise ValueError(f"the pointer at kernel argument offset {offset} is in no tensor")
            elif kind == "by_value":
                for at in range(-(-offset // 8) * 8, min(offset + width, n_bytes) - 7, 8):
                    if address := struct.unpack_from("<Q", self.data, at)[0]:
                        self.address(at, address)

    def address(self, offset: int, address: int, ranges: dict[int, int] | None = None) -> bool:
        tensor = next((t for t in self._tensors.values() if t.data_ptr() == address), None)
        if tensor is None:
            if self._live is None:
                import gc

                import torch

                self._live = [o for o in gc.get_objects() if isinstance(o, torch.Tensor)]
            tensor = max(
                (t for t in self._live if t.data_ptr() == address and t.numel()),
                key=lambda t: t.numel(),
                default=None,
            )
        if tensor is not None:
            self.tensor(offset, tensor)
            return True
        block = next((b for b in self._allocations() if b[0] <= address < b[1]), None)
        if block is None and ranges:
            block = next((b for b in ranges.items() if b[0] <= address < b[1]), None)
            if block is not None:
                self._expired.add(self._unnamed_array(address, offset))
        if block is None:
            return False
        start, end = block
        if start not in self._workspaces:
            self._fresh.add(start)
        name = self._unnamed_array(address, offset)
        self._scratch[name] = (start, end, address)
        kind = "out" if start in self._fresh else "in"
        self._add_array({"name": name, "kind": kind, "dtype": "i32", "shape": [(end - address) // 4]})
        self._extents[name] = end - address
        self._pointers[offset] = name
        struct.pack_into("<Q", self.data, offset, address)
        return True

    def buffer(self, offset: int, name: str, n_bytes: int) -> None:
        self._arrays[name] = {"name": name, "kind": "out", "dtype": "i32", "shape": [-(-n_bytes // 4)]}
        self._extents[name] = n_bytes
        self._pointers[offset] = name

    def value(self, offset: int, width: int, value: Any) -> None:
        if isinstance(value, float) and width in (4, 8):
            struct.pack_into("<f" if width == 4 else "<d", self.data, offset, value)
        elif isinstance(value, int) and width in (1, 2, 4, 8):
            self.data[offset : offset + width] = (value & ((1 << 8 * width) - 1)).to_bytes(width, "little")
        else:
            raise ValueError(f"a {width}-byte kernel argument for {type(value).__name__}")

    def fields(self, pending: dict[str, Callable[[], None]]) -> dict[str, Any]:
        self._workspaces |= self._fresh
        for name, (tensor, words) in self._sources.items():
            array = self._arrays[name]
            owner = self._owners.get(name)
            if (
                owner is not None
                and array["kind"] == "in"
                and array["dtype"] == "i32"
                and words <= _CONTENTS_LIMIT
            ):
                if owner in pending:
                    pending[owner]()
                array["contents"] = tensor.as_strided((words,), (1,), tensor.storage_offset()).tolist()
        params: list[dict[str, Any]] = []
        offset = 0
        while offset < len(self.data):
            if offset in self._pointers:
                params.append({"ptr": self._pointers[offset]})
                offset += 8
            else:
                params.append({"int": struct.unpack_from("<i", self.data, offset)[0]})
                offset += 4
        return {
            "kernel": self._kernel,
            "grid": self._grid,
            "block": self._block,
            "dynamic_shared_bytes": self._dynamic_shared_bytes,
            "arrays": list(self._arrays.values()),
            "params": params,
        }

    def capsule(
        self,
        directory: Path,
        code_object: Path,
        arch: str,
        uninitialized: set[str] | None = None,
        pending: dict[str, Callable[[], None]] | None = None,
        device_inputs: set[str] | None = None,
        empty_storage: Collection[Any] = (),
    ) -> dict[str, Any]:
        import torch

        if self._expired:
            names = ", ".join(sorted(self._expired))
            return {"capsule_skip_reason": f"capsule: {names} released before the launch"}
        sizes: dict[str, int] = {}
        sources = {}
        patches = {}
        workspaces = {}
        for name in self._arrays:
            owner = self._owners.get(name, name)
            size = self._extents[name]
            offset = 0
            if name in self._scratch:
                start, end, address = self._scratch[name]
                owner = workspaces.setdefault(start, name)
                offset = address - start
            elif name in self._sources:
                tensor, _ = self._sources[name]
                offset = tensor.storage_offset() * tensor.element_size()
                if owner not in (uninitialized or ()) and (
                    name in self._owners or tensor.untyped_storage() not in empty_storage
                ):
                    sources[owner] = tensor
            sizes[owner] = max(sizes.get(owner, 0), offset + size)
            patches[name] = owner, offset
        unknown = [
            name
            for name, array in self._arrays.items()
            if array["kind"] == "in" and patches[name][0] not in sources
        ]
        if unknown:
            return {
                "capsule_skip_reason": f"capsule: {', '.join(unknown)} holds what an earlier launch the"
                " extraction did not run would have written"
            }
        n_bytes = sum(sizes[name] for name in sources)
        if n_bytes > CAPSULE_LIMIT_BYTES:
            return {
                "capsule_skip_reason": f"capsule: {n_bytes >> 20} MiB of input arrays exceed the"
                f" {CAPSULE_LIMIT_BYTES >> 20} MiB a capsule holds"
            }
        if device_inputs and device_inputs.intersection(sources):
            return {"needs_runtime": True, "capsule_skip_reason": "capsule: the input requires device RNG"}
        directory.mkdir(parents=True, exist_ok=True)
        arrays = []
        for name, size in sizes.items():
            blob = None
            if name in sources:
                if pending and name in pending:
                    pending[name]()
                tensor = sources[name]
                blob = directory / f"array{len(arrays)}.bin"
                flat = torch.empty(0, dtype=torch.uint8, device=tensor.device)
                flat.set_(tensor.untyped_storage())
                if size > flat.numel():
                    raise ValueError(f"{name} needs {size} bytes but its storage holds {flat.numel()}")
                blob.write_bytes(flat[:size].cpu().numpy().tobytes())
            arrays.append(
                {
                    "name": name,
                    "size_bytes": size,
                    "blob_path": None if blob is None else str(blob),
                }
            )
        explicit_bytes = max((offset + width for offset, width, _ in self.explicit), default=0)
        capsule = {
            "code_object_path": str(code_object),
            "kernel": self._kernel,
            "arch": arch,
            "grid": self._grid,
            "block": self._block,
            "dynamic_shared_bytes": self._dynamic_shared_bytes,
            "kernarg_hex": bytes(self.data[:explicit_bytes]).hex(),
            "pointer_patches": [
                {"offset": offset, "array": patches[name][0], "byte_offset": patches[name][1]}
                for offset, name in sorted(self._pointers.items())
            ],
            "arrays": arrays,
        }
        path = directory / "capsule.json"
        path.write_text(json.dumps(capsule, indent=1), encoding="utf-8")
        return {"capsule_path": str(path)}

    def _unnamed_array(self, address: int, offset: int) -> str:
        return self._unnamed.setdefault(address, f"workspace{offset}")

    def _add_array(self, array: dict[str, Any]) -> None:
        seen = self._arrays.get(array["name"])
        if seen is not None and (seen["dtype"], seen["shape"]) != (array["dtype"], array["shape"]):
            raise ValueError(f"array `{array['name']}` is passed as two different arrays")
        self._arrays[array["name"]] = seen | array if seen is not None else array

    def _allocations(self) -> list[tuple[int, int]]:
        if self._blocks is None:
            self._blocks = allocations()
        return self._blocks
