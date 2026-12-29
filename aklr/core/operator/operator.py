# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import enum
from collections.abc import Iterable
from typing import Any, final

import torch

from aklr.core.operator.baseline import Baseline, DistBaseline
from aklr.core.operator.definition import Definition, Scalar, Tensor
from aklr.core.operator.initializer import Initializer
from aklr.core.operator.reference import DistReference, Reference
from aklr.core.operator.utils import Hashed
from aklr.core.operator.workload import FixedValue, RangeValue, ScalarValue, TensorValue, Value, Workload

# an attribute set on a tensor is a mark if of one of these types, as aiter's is_shuffled is
MARK_TYPES = (bool, int, str, type(None))


class Operator(Hashed):
    """One operator: its interface, its right answer, what it must beat, and how its test inputs are
    made. A call is its inputs by name, as Definition.bind gives them.

    An operator sets every field below but env_vars, and may override supports, fingerprint and
    infer_outputs. The methods after them are the framework's: an operator leaves them as they are.
    """

    name: str  # engine.function@version, the version that of the function's interface
    requires: dict[str, str]  # the engine versions it was tested on, such as {"aiter": "==0.1.30"}
    definition: Definition
    reference: type[Reference]
    baseline: type[Baseline]
    initializer: type[Initializer]
    # The environment variables that change the engine's function, the only ones a kernel's env may set. A
    # kernel of empty env is used whatever they are: supports or the workload tells apart calls they change.
    env_vars: tuple[str, ...] = ()

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether the call is one the Definition allows; a call not supported is left to the engine. An
        operator overrides this for what its Definition cannot say, with super().supports(call) and its own.
        The runtime asks once per fingerprint, so it goes by nothing the fingerprint leaves out.
        """
        return cls.matches_definition(call)

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        """What the runtime keeps a call's kernel by: each tensor as _tensor_key has it, each other input
        as it is. An operator overrides this for an input that changes from call to call yet picks no
        kernel: it puts None in its place, then calls this.
        """
        return tuple(
            _tensor_key(value) if isinstance(value, torch.Tensor) else value for value in call.values()
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """The outputs of a call as meta tensors: shape and dtype, no data. By default an output's axes are
        read off the input tensors and its dtype is its only allowed one; an operator overrides this when
        that is not enough.
        """
        sizes = cls.axis_sizes(call)
        outputs: dict[str, torch.Tensor] = {}
        for name, out in cls.definition.outputs.items():
            unknown = [axis.name for axis in out.shape if axis.name not in sizes]
            if unknown or len(out.dtypes) != 1:
                why = f"no input has axes {unknown}" if unknown else f"it may be any of {out.dtypes}"
                raise NotImplementedError(
                    f"{cls.__name__} cannot infer {name}: {why}; override infer_outputs"
                )
            shape = [sizes[axis.name] for axis in out.shape]
            outputs[name] = torch.empty(shape, dtype=out.dtypes[0], device="meta")
        return outputs

    # ---- the framework's: not for an operator to override ----

    @classmethod
    def matches_definition(cls, call: dict[str, Any]) -> bool:
        """Whether the call is one the Definition allows. It reads no tensor's data, so torch.compile can
        trace it.
        """
        for name, arg in cls.definition.inputs.items():
            value = call[name]
            if value is None:
                if not arg.optional:
                    return False
            elif isinstance(arg, Tensor):
                if not isinstance(value, torch.Tensor) or value.dtype not in arg.dtypes:
                    return False
            elif isinstance(value, torch.Tensor) or (arg.values and value not in arg.values):
                return False
        try:
            cls.axis_sizes(call)
        except ValueError:
            return False
        return True

    @classmethod
    def axis_sizes(cls, call: dict[str, Any]) -> dict[str, int]:
        """The size of each axis in a call. Raises ValueError where a tensor has other dims than its input
        is defined with, or two tensors size one axis differently.
        """
        sizes: dict[str, int] = {}
        for name, arg in cls.definition.inputs.items():
            value = call[name]
            if isinstance(arg, Tensor) and isinstance(value, torch.Tensor):
                if value.dim() != len(arg.shape):
                    raise ValueError(f"{name} has {value.dim()} dims, its definition {len(arg.shape)}")
                for axis, size in zip(arg.shape, value.shape, strict=True):
                    if sizes.setdefault(axis.name, size) != size:
                        raise ValueError(
                            f"{name}: {axis.name} is {size}, another input has {sizes[axis.name]}"
                        )
        return sizes

    @classmethod
    def workload_from_call(cls, call: dict[str, Any]) -> Workload:
        """The workload a supported call reads as, fixed in full."""
        inputs: dict[str, Value] = {}
        for name, arg in cls.definition.inputs.items():
            value = call[name]
            if isinstance(arg, Tensor):
                inputs[name] = TensorValue(dtype=None if value is None else value.dtype)
            else:
                # a function that takes a tuple takes a list too: one workload is for both
                listed = arg.type is tuple and isinstance(value, list)
                inputs[name] = ScalarValue(value=tuple(value) if listed else value)
        axes: dict[str, Value] = {name: FixedValue(size=size) for name, size in cls.axis_sizes(call).items()}
        return Workload(operator=cls.name, axes=axes, inputs=inputs)

    @classmethod
    def workload_from_json(cls, data: dict[str, Any]) -> Workload:
        """A workload of this operator from JSON. Raises ValueError for what the Definition does not
        allow, and for one not fixed in full that has no trace.
        """
        if data.get("operator") != cls.name:
            raise ValueError(f"a workload of {data.get('operator')}, not {cls.name}")
        unknown = set(data) - {"operator", "axes", "inputs", "traces"}
        if unknown:
            raise ValueError(f"a workload has no {sorted(unknown)}")
        axes, inputs, traces = data.get("axes", {}), data.get("inputs", {}), data.get("traces", [])
        if not isinstance(axes, dict) or not isinstance(inputs, dict):
            raise ValueError("axes and inputs are each written by name")
        if not isinstance(traces, list) or not all(isinstance(trace, str) for trace in traces):
            raise ValueError(f"traces {traces!r} is not a list of files")
        names = cls._axis_names(cls.definition.inputs.values())
        workload = Workload(
            operator=cls.name,
            axes={name: _axis_from_json(name, value, names) for name, value in axes.items()},
            inputs={name: _input_from_json(name, value, cls.definition) for name, value in inputs.items()},
            traces=list(traces),
        )
        if not workload.traces and not cls.is_fixed(workload):
            raise ValueError(f"{cls.name}: a workload not fixed in full needs a trace")
        return workload

    @classmethod
    def is_fixed(cls, workload: Workload) -> bool:
        """Whether the workload is fixed in full, as a call reads: every input written, and every axis of
        the tensors passed written as one size.
        """
        passed = [
            arg
            for name, arg in cls.definition.inputs.items()
            if isinstance(arg, Tensor) and workload.inputs.get(name) != TensorValue(dtype=None)
        ]
        return (
            set(workload.inputs) == set(cls.definition.inputs)
            and set(workload.axes) == cls._axis_names(passed)
            and all(isinstance(value, FixedValue) for value in workload.axes.values())
        )

    @final
    @classmethod
    def inputs_from_workload(cls, workload: Workload, seed: int) -> list[dict[str, Any]]:
        """The groups of inputs the Initializer makes for the workload, the same for the same seed. Raises
        ValueError unless there is one at least, and each is a call the operator supports and the workload
        contains.
        """
        made_by = cls.initializer.__name__
        groups = cls.initializer(cls.definition).generate(workload, seed)
        if not groups:
            raise ValueError(f"{made_by} made no inputs for {workload.operator}")
        for group in groups:
            if set(group) != set(cls.definition.inputs):
                raise ValueError(
                    f"{made_by} made inputs {sorted(group)}, "
                    f"not the definition's {sorted(cls.definition.inputs)}"
                )
            if not cls.supports(group):
                raise ValueError(f"{made_by} made inputs {cls.name} does not support")
            made = cls.workload_from_call(group)
            if not workload.contains(made):
                raise ValueError(f"{made_by} made inputs outside the workload: {made.to_json()}")
        return groups

    @classmethod
    def _axis_names(cls, args: Iterable[Tensor | Scalar]) -> set[str]:
        """The axes of the tensors among these inputs of the Definition, by name."""
        return {axis.name for arg in args if isinstance(arg, Tensor) for axis in arg.shape}


class DistOperator(Operator):
    """An operator several GPUs compute together, one process per GPU: every process calls the function
    with its own inputs, and the function talks to the other processes. The number of GPUs is an axis of
    its workloads, ranks.
    """

    reference: type[DistReference]
    baseline: type[DistBaseline]

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        for field, kind in (("reference", DistReference), ("baseline", DistBaseline)):
            if hasattr(cls, field) and not issubclass(getattr(cls, field), kind):  # a base class may set none
                raise TypeError(f"{cls.__name__}: its {field} must be a {kind.__name__}")

    @classmethod
    def workload_from_json(cls, data: dict[str, Any]) -> Workload:
        """As Operator's, and raises ValueError unless ranks is written as one size: evaluation runs the
        workload on that many GPUs.
        """
        workload = super().workload_from_json(data)
        if not isinstance(workload.axes.get("ranks"), FixedValue):
            raise ValueError(f"{cls.name}: a workload needs ranks as one size")
        return workload

    @classmethod
    def _ranks(cls, call: dict[str, Any]) -> int:
        """The number of GPUs computing the call: the size of torch.distributed's group, 1 without one."""
        return torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        return (cls._ranks(call), *super().fingerprint(call))

    @classmethod
    def _axis_names(cls, args: Iterable[Tensor | Scalar]) -> set[str]:
        return super()._axis_names(args) | {"ranks"}

    @classmethod
    def axis_sizes(cls, call: dict[str, Any]) -> dict[str, int]:
        return super().axis_sizes(call) | {"ranks": cls._ranks(call)}


def _tensor_key(tensor: torch.Tensor) -> tuple[Any, ...]:
    """What of a tensor goes into a fingerprint."""
    attributes = tensor.__dict__
    return (
        tensor.shape,
        tensor.dtype,
        tensor.stride(),  # triton: an int is 1, divisible by 16, or neither
        tensor.device,  # triton keeps its versions per device
        tensor.data_ptr() % 16 == 0,  # triton: an address divisible by 16 or not
        tensor.untyped_storage().nbytes() <= 2**31 - 1,  # triton on AMD: within 2 GB or not
        # its marks, which supports may go by
        tuple(sorted(item for item in attributes.items() if type(item[1]) in MARK_TYPES))
        if attributes
        else (),
    )


def _axis_from_json(name: str, data: Any, names: set[str]) -> Value:
    if name in names and isinstance(data, dict):
        if list(data) == ["fixed"] and _is_size(data["fixed"]):
            return FixedValue(size=data["fixed"])
        sizes = data["range"] if list(data) == ["range"] else None
        if isinstance(sizes, list) and len(sizes) == 2 and all(map(_is_size, sizes)) and sizes[0] <= sizes[1]:
            return RangeValue(min=sizes[0], max=sizes[1])
    raise ValueError(
        f"axis {name}: {data} must be an axis of the operator, as {{'fixed': size}} or"
        " {'range': [min, max]} with min <= max"
    )


def _is_size(value: Any) -> bool:
    return type(value) is int and value >= 0  # not a bool


def _input_from_json(name: str, data: Any, definition: Definition) -> Value:
    arg = definition.inputs.get(name)
    if isinstance(arg, Tensor) and isinstance(data, dict) and list(data) == ["tensor"]:
        tensor = data["tensor"]  # {"dtype": name}; None for one not passed
        if tensor is None or (isinstance(tensor, dict) and list(tensor) == ["dtype"]):
            dtype = None if tensor is None else _dtype(tensor["dtype"])
            if dtype in arg.dtypes or (dtype is None and arg.optional):
                return TensorValue(dtype=dtype)
    if isinstance(arg, Scalar) and isinstance(data, dict) and list(data) == ["scalar"]:
        value = _decode(arg.type, data["scalar"])
        if value is None:
            allowed = arg.optional
        else:
            # an int may be written for a float
            typed = isinstance(value, arg.type) or (arg.type is float and type(value) is int)
            allowed = typed and (not arg.values or value in arg.values)
        if allowed:
            return ScalarValue(value=value)
    raise ValueError(f"input {name}: {data} is not what the definition allows")


def _decode(kind: type, value: Any) -> Any:
    """The inverse of workload's _encode."""
    if value is None:
        return None
    if kind is torch.dtype:
        return _dtype(value)
    if issubclass(kind, enum.Enum):
        if not isinstance(value, str) or value not in kind.__members__:
            raise ValueError(f"{value!r} is not a member of {kind.__name__}")
        return kind[value]
    if kind is tuple and isinstance(value, list):  # JSON has lists only
        return tuple(value)
    return value


def _dtype(name: Any) -> torch.dtype:
    dtype = getattr(torch, name, None) if isinstance(name, str) else None
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"{name!r} is not a torch dtype")
    return dtype
