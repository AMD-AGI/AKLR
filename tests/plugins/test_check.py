# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""python -m aklr check on the made-up operator, right and with one thing wrong at a time."""

import contextlib
import copy
import dataclasses
import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from aklr.core.operator import Axis, Definition, Tensor
from aklr.core.runtime import dispatch, dispatcher
from aklr.evaluation.processes import Processes
from aklr.plugins import check
from tests.fake_op.kernels import workload
from tests.machine import needs_gpu


@pytest.fixture
def with_workload(operator):
    """The made-up operator, which has no kernel, with a workload in its workloads/."""
    directory = Path(inspect.getfile(operator)).parent / "workloads"
    directory.mkdir()
    (directory / "made_up.json").write_text(json.dumps({"description": "", "workloads": [workload(4)]}))
    return operator


def call_result(operator) -> check.CheckResult:
    return check._run_check(operator.name, "call", check._check_call, operator)


def test_an_operator_without_a_kernel_is_checked_on_its_workloads(with_workload):
    assert call_result(with_workload).passed is True


def test_an_operator_without_a_workload_is_not_checked_and_does_not_fail(operator):
    result = call_result(operator)
    assert result.passed is None and "no workload" in result.reason


def test_a_reference_that_changes_an_input_fails(with_workload, monkeypatch):
    monkeypatch.setattr(with_workload.reference, "run", lambda self, a, b, negate=False: a.add_(b))
    result = call_result(with_workload)
    assert result.passed is False and "['a'] are written" in result.reason


def test_outputs_inferred_with_another_shape_fail(with_workload, monkeypatch):
    wrong = {"y": torch.empty(4, 1, device="meta")}
    monkeypatch.setattr(with_workload, "infer_outputs", lambda call: wrong)
    result = call_result(with_workload)
    assert result.passed is False and "infer_outputs says 'y'" in result.reason


def test_a_reference_that_compares_other_than_the_mutable_tensors_fails(operator, monkeypatch):
    monkeypatch.setattr(operator.reference, "criteria", {})
    with pytest.raises(ValueError, match="criteria compare"):
        check._check_definition(operator)


F32 = (torch.float32,)
m = Axis(name="m", description="rows")


def tensor(**settings) -> Tensor:
    return Tensor(shape=(m,), dtypes=F32, description="a tensor", **settings)


def test_an_input_that_must_be_given_after_an_optional_one_fails():
    class Misordered:
        definition = Definition(
            description="y = b",
            inputs={"a": tensor(optional=True), "b": tensor()},
            outputs={"y": tensor(mutable=True)},
        )

    with pytest.raises(ValueError, match="'b' comes after optional input 'a'"):
        check._check_input_order(Misordered)


class Doubled:
    """out = 2 * x, written into out and returned."""

    definition = Definition(
        description="out = 2 * x",
        inputs={"x": tensor(), "out": tensor(mutable=True)},
        outputs={"out": tensor(mutable=True)},
    )


@pytest.mark.parametrize(
    ("run", "error"),
    [
        (lambda x, out: 2 * x, "returned as a new tensor"),
        (lambda x, out: out.copy_(x.mul_(2)), "are written"),
    ],
)
def test_a_call_that_does_not_keep_to_the_definition_fails(run, error):
    reference = type("DoubledReference", (), {"run": staticmethod(run)})
    operator = type("DoubledOperator", (Doubled,), {"reference": reference})
    with pytest.raises(ValueError, match=error):
        check._check_reference(operator, {"x": torch.ones(2), "out": torch.zeros(2)})


def test_a_baseline_that_does_not_take_an_input_fails(operator, monkeypatch):
    monkeypatch.setattr(operator.baseline, "run", lambda self, a, b: a + b)
    with pytest.raises(ValueError, match=r"SumBaseline\.run"):
        check._check_definition(operator)


def test_a_dtype_without_a_criterion_fails(operator, monkeypatch):
    monkeypatch.setattr(operator.reference, "criteria", {"y": {}})
    with pytest.raises(ValueError, match=r"none for 'y' in torch\.float32"):
        check._check_definition(operator)


def test_outputs_inferred_in_another_order_fail(with_workload, monkeypatch):
    monkeypatch.setattr(with_workload, "infer_outputs", lambda call: {"z": call["a"], "y": call["a"]})
    result = call_result(with_workload)
    assert result.passed is False and "infer_outputs gives ['z', 'y']" in result.reason


def test_a_workload_of_an_operator_that_is_not_there_fails(with_workload):
    directory = Path(inspect.getfile(with_workload)).parent
    check._check_names(directory, [with_workload], [])
    with pytest.raises(ValueError, match="no operator here is named"):
        check._check_names(directory, [], [])


def test_two_operators_of_one_name_fail(operator, tmp_path):
    with pytest.raises(ValueError, match="another operator is named"):
        check._check_names(tmp_path, [operator], [operator])


@pytest.mark.parametrize(("passed", "right"), [("a, b", True), ("a", False), ("*all_of_them", True)])
def test_a_dispatcher_called_without_a_required_input_fails(operator, passed, right):
    (Path(inspect.getfile(operator)).parent / "layer.py").write_text(
        f"""class Ours(Engines):
    def __init__(self):
        self._dispatch = dispatcher(operator.{operator.__name__}, fallback=super().forward)

    def forward(self, a, b):
        return self._dispatch({passed})
"""
    )
    if right:
        check._check_dispatcher_calls(operator)
        return
    with pytest.raises(ValueError, match=r"layer\.py:6"):
        check._check_dispatcher_calls(operator)


@pytest.mark.parametrize(
    ("source", "right"),
    [
        ("run = dispatcher(operator.OP, fallback=f)\ndef g(a):\n    return run(a)", False),
        ("def g(a):\n    return runtime.dispatcher(operator.OP, fallback=f)(a)", False),
        ("class A:\n    def g(self, a):\n        self.d: Any = dispatcher(OP, f)\n        self.d(a)", False),
        # which dispatcher a call reaches is not known: no finding
        (
            "class A:\n    def g(self, a):\n        if a:\n            self.d = dispatcher(OP, f)\n"
            "        else:\n            self.d = dispatcher(Other, f)\n        self.d(a)",
            True,
        ),
        ("run = dispatcher(OP, f)\ndef g(run, a):\n    return run(a)", True),
        (
            "class A:\n    def g(self):\n        self.d = dispatcher(OP, f)\n"
            "class B:\n    def g(self, a):\n        self.d(a)",
            True,
        ),
        ("run = dispatcher(Other, f)\nrun(1)", True),
    ],
)
def test_a_dispatchers_calls_are_judged_only_where_the_source_tells_which_it_is(operator, source, right):
    path = Path(inspect.getfile(operator)).parent / "layer.py"
    path.write_text(source.replace("OP", operator.__name__))
    with contextlib.nullcontext() if right else pytest.raises(ValueError, match="'b' is not given"):
        check._check_dispatcher_calls(operator)


def test_a_static_run_takes_no_self(operator, monkeypatch):
    monkeypatch.setattr(operator.reference, "run", staticmethod(lambda a, b, negate=False: a + b))
    check._check_signatures(operator)


def raises(error):
    def run(self, a, b, negate=False):
        raise error

    return run


def test_what_the_machine_cannot_do_is_no_finding(with_workload, monkeypatch):
    monkeypatch.setattr(with_workload.reference, "run", raises(torch.OutOfMemoryError("full")))
    assert call_result(with_workload).passed is None
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(with_workload.reference, "run", raises(RuntimeError("no such op for fake tensors")))
    assert call_result(with_workload).passed is None
    monkeypatch.setattr(with_workload.reference, "run", raises(TypeError("a bug")))
    assert call_result(with_workload).passed is False


def test_a_reference_may_use_a_constant_of_its_file(with_workload, monkeypatch):
    constant = torch.zeros(1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(with_workload.reference, "run", lambda self, a, b, negate=False: a + b + constant)
    assert call_result(with_workload).passed is True


def test_a_library_the_initializer_needs_may_be_missing(with_workload, monkeypatch):
    def generate(self, workload, seed):
        raise ModuleNotFoundError("No module named 'sgl_kernel'", name="sgl_kernel")

    monkeypatch.setattr(with_workload.initializer, "generate", generate)
    result = call_result(with_workload)
    assert result.passed is None and "sgl_kernel" in result.reason


def test_a_workload_file_that_is_not_one_is_named(with_workload):
    directory = Path(inspect.getfile(with_workload)).parent
    (directory / "workloads" / "broken.json").write_text("{}")
    with pytest.raises(ValueError, match=r"broken\.json has no list of workloads"):
        check._check_names(directory, [with_workload], [])


def test_an_engine_that_does_not_load_or_find_aklr_is_no_finding(monkeypatch):
    def fail(name):
        raise OSError("libamdhip64.so: cannot open shared object file")

    monkeypatch.setattr(check, "find_spec", lambda name: object())
    monkeypatch.setattr(check.importlib, "import_module", fail)
    with pytest.raises(check._NotCheckedError, match="does not load here"):
        check._import_engine("vllm")
    monkeypatch.setattr(check, "entry_points", lambda **_: ())
    with pytest.raises(check._NotCheckedError, match="not installed with pip"):
        check._register_aiter_provider()


def test_the_declaration_for_the_engine_installed_is_the_one_checked(operator, monkeypatch):
    old, new = type("Old", (), {}), type("New", (), {})
    monkeypatch.setattr(operator, "requires", {})
    monkeypatch.setattr(check, "_engine_of", lambda operator: "vllm")
    monkeypatch.setattr(check, "_declarations", lambda engine: ([], [(old, "<1"), (new, ">=1")]))
    monkeypatch.setattr(check, "_uses", lambda subclass, operator: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    unsatisfied = lambda requires: ["vllm 1.0 is not <1"] if requires.get("vllm") == "<1" else []  # noqa: E731 - short
    monkeypatch.setattr(check, "unsatisfied_requirements", unsatisfied)
    assert check._find_takeover(operator).subclasses == (new,)


def test_what_the_engines_own_method_raises_is_no_finding(subclass):
    class Failing(Engines):
        def forward(self, a, b, *, negate):
            raise RuntimeError("not on this GPU")

    with pytest.raises(check._NotCheckedError, match="engine's own forward raises"):
        subclass.error(lambda self, a, b, *, negate: a + b, engine=Failing)


def test_a_kernel_may_leave_out_optional_outputs_that_are_none():
    outputs = {"y": tensor(mutable=True), "z": tensor(mutable=True, optional=True)}
    optional = type("Optional", (), {"definition": Definition(description="", inputs={}, outputs=outputs)})
    y = torch.ones(1)
    _, both, one, bare = check._returned_forms(optional, (y, None))
    assert (len(both), len(one)) == (2, 1) and bare is y
    assert all(len(form) == 2 for form in check._returned_forms(optional, (y, y)))
    assert check._returned_forms(Doubled, y) == [y]


class Engines:
    """An engine's class: as the made-up operator, and taking what the operator does not."""

    def forward(self, a, b: torch.Tensor | None, *, negate):
        y = a.clone() if b is None else a + b
        return -y if negate else y


class SubclassCheck:
    """The check of a subclass of an engine's class, whose method the baseline calls on layer."""

    def __init__(self, operator, monkeypatch):
        self.operator, self.monkeypatch = operator, monkeypatch

    def error(self, forward, engine=Engines, layer=None, init=None, change="", dtype=torch.float32) -> str:
        """What is wrong with a subclass with this forward, "" for nothing."""
        engine = type("Engine", (engine,), dict(vars(engine)))  # its methods are watched from here on
        members = {"forward": forward} | ({"__init__": init} if init else {})
        cls = type("Ours", (engine,), members)
        check._watch_method(engine, "forward")
        layer = engine() if layer is None else layer
        run = lambda self, a, b, negate=False: engine.forward(layer, a, b, negate=negate)  # noqa: E731 - as a method
        self.monkeypatch.setattr(self.operator.baseline, "run", run)
        a = torch.ones(2, 3, dtype=dtype)
        group = {"a": a, "b": a.clone(), "negate": False}
        try:
            check._check_subclasses(self.operator, (cls,), group, change)
        except ValueError as e:
            return str(e)
        return ""


@pytest.fixture
def subclass(operator, monkeypatch):
    """On the CPU: the runtime looks for a call's GPU."""
    monkeypatch.setattr(dispatch, "_device", lambda call: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "device", contextlib.nullcontext)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return SubclassCheck(operator, monkeypatch)


def test_a_subclass_that_keeps_from_the_dispatcher_what_the_operator_does_not_take_is_right(
    operator, subclass
):
    choose = dispatcher(operator, fallback=lambda a, b, negate=False: Engines().forward(a, b, negate=negate))

    def forward(self, a, b, *, negate):
        if b is None:
            return Engines.forward(self, a, b, negate=negate)
        return choose(a, b, negate)

    assert subclass.error(forward) == ""
    assert subclass.error(forward, change="b = None") == ""


def test_none_for_an_argument_the_engine_declares_optional_is_the_engines_where_infer_outputs_reads_it(
    operator, subclass, monkeypatch
):
    monkeypatch.setattr(operator, "infer_outputs", lambda call: {"y": call["b"].to("meta")})
    choose = dispatcher(operator, fallback=lambda a, b, negate=False: Engines().forward(a, b, negate=negate))
    forward = lambda self, a, b, *, negate: choose(a, b, negate)  # noqa: E731 - as a method
    assert subclass.error(forward, change="b = None") == ""
    assert subclass.error(forward, change="a = None") == ""  # the engine does not take that


def test_a_subclass_that_leaves_the_call_to_the_engine_is_not_checked_with_a_kernel(subclass):
    forward = lambda self, a, b, *, negate: Engines.forward(self, a, b, negate=negate)  # noqa: E731 - as a method
    with pytest.raises(check._NotCheckedError, match="leaves the call to the engine"):
        subclass.error(forward)


@pytest.fixture
def served(operator):
    """A forward that hands each call to a dispatcher of the made-up operator."""
    choose = dispatcher(operator, fallback=lambda a, b, negate=False: Engines().forward(a, b, negate=negate))
    return lambda self, a, b, *, negate: choose(a, b, negate)


def test_the_changes_are_those_an_engine_may_make(operator, monkeypatch):
    a = torch.ones(2, 3, dtype=torch.bfloat16)
    inputs = {"a": a, "b": a.float(), "negate": False}
    served = ["torch.bfloat16 as torch.float16", "torch.bfloat16 as torch.float32"]
    of_a, of_b = ["a = None", "a[None]"], ["b = None", "b[None]"]
    changes = check._changed_inputs(operator, inputs)
    assert list(changes) == [*of_a, "a as torch.float32", *of_b, *served]
    assert changes["a[None]"]["a"].shape == (1, 2, 3)
    dtypes = lambda change: (changes[change]["a"].dtype, changes[change]["b"].dtype)  # noqa: E731 - short
    assert dtypes(served[0]) == (torch.float16, torch.float32)
    allow(operator, monkeypatch, torch.float32, torch.float16)
    changes = check._changed_inputs(operator, inputs)
    assert "b as torch.float16" in changes and "b as torch.bfloat16" not in changes


def allow(operator, monkeypatch, *dtypes):
    """Has the made-up operator take a and b in these dtypes."""
    inputs = operator.definition.inputs
    for name in ("a", "b"):
        monkeypatch.setitem(inputs, name, dataclasses.replace(inputs[name], dtypes=dtypes))


@pytest.mark.parametrize(
    ("change", "dtype"),
    [("torch.bfloat16 as torch.float16", torch.bfloat16), ("a[None]", torch.float32)],
)
def test_a_call_the_definition_does_not_allow_that_is_compiled_as_the_operators_fails(
    operator, subclass, served, monkeypatch, change, dtype
):
    outputs = {"y": torch.empty(2, 3, device="meta")}
    monkeypatch.setattr(operator, "infer_outputs", lambda call: outputs)
    assert subclass.error(served, change=change, dtype=dtype) == ""
    monkeypatch.setattr(operator, "matches_definition", lambda call: True)
    monkeypatch.setattr(operator, "supports", lambda call: False)
    assert "torch.compile was told" in subclass.error(served, change=change, dtype=dtype)


def test_outputs_inferred_wrong_for_a_call_only_supports_refuses_fail(
    operator, subclass, served, monkeypatch
):
    allow(operator, monkeypatch, torch.float32, torch.float16)
    monkeypatch.setattr(operator, "supports", lambda call: call["a"].dtype == call["b"].dtype)
    monkeypatch.setattr(operator, "infer_outputs", lambda call: {"y": call["a"].to("meta")})
    change = "a as torch.float16"
    assert "torch.compile was told" in subclass.error(served, change=change)
    promoted = lambda call: {"y": (call["a"] + call["b"]).to("meta")}  # noqa: E731 - as a method
    monkeypatch.setattr(operator, "infer_outputs", promoted)
    assert subclass.error(served, change=change) == ""


def test_a_fingerprint_that_raises_for_a_call_the_operator_does_not_support_fails(
    operator, subclass, served, monkeypatch
):
    monkeypatch.setattr(operator, "fingerprint", lambda call: (call["b"].shape,))
    assert subclass.error(served) == ""
    assert "has no attribute 'shape'" in subclass.error(served, change="b = None")


def test_a_subclass_whose_fallback_is_not_the_engines_fails(operator, subclass):
    choose = dispatcher(operator, fallback=lambda a, b, negate=False: a - b)
    forward = lambda self, a, b, *, negate: choose(a, b, negate)  # noqa: E731 - as a method
    assert "not the engine's" in subclass.error(forward)


def test_an_engine_whose_own_result_changes_from_call_to_call_is_no_finding(operator, subclass):
    class Unwritten(Engines):
        def forward(self, a, b, *, negate):
            return torch.rand(2, 3) * 1e6

    choose = dispatcher(
        operator, fallback=lambda a, b, negate=False: Unwritten().forward(a, b, negate=negate)
    )
    forward = lambda self, a, b, *, negate: choose(a, b, negate)  # noqa: E731 - as a method
    assert subclass.error(forward, engine=Unwritten) == ""


def test_a_wrong_inferred_shape_fails_also_where_the_engine_does_not_compile_whole(
    operator, subclass, monkeypatch
):
    """As vLLM's GroupedTopk with a fused shared expert."""

    class Uncompiled(Engines):
        def forward(self, a, b, *, negate):
            torch._dynamo.graph_break()
            return a + b

    monkeypatch.setattr(operator, "infer_outputs", lambda call: {"y": torch.empty(2, 4, device="meta")})
    choose = dispatcher(operator, fallback=lambda a, b, negate=False: a + b)
    forward = lambda self, a, b, *, negate: choose(a, b, negate)  # noqa: E731 - as a method
    assert "torch.compile was told" in subclass.error(forward, engine=Uncompiled)


def test_a_baseline_that_passes_a_stand_in_for_the_engines_object_is_checked(operator, subclass):
    """The subclass is built with the stand-in's attributes, and lacking one is no finding."""

    def init(self):
        super(type(self), self).__init__()
        self._dispatch = dispatcher(operator, fallback=lambda a, b, negate=False: a + b)

    def forward(self, a, b, *, negate):
        return self._dispatch(a, b, self.negated)

    assert subclass.error(forward, layer=SimpleNamespace(negated=False), init=init) == ""
    with pytest.raises(check._NotCheckedError, match="negated"):
        subclass.error(forward, layer=SimpleNamespace(), init=init)


def test_a_method_sees_what_the_baseline_has_set_up_for_its_call(operator, subclass, monkeypatch):
    context = []

    class InContext(Engines):
        def forward(self, a, b, *, negate):
            return a + b + context[0]

    choose = dispatcher(operator, fallback=lambda a, b, negate=False: a + b + context[0])
    forward = lambda self, a, b, *, negate: choose(a, b, negate)  # noqa: E731 - as a method
    set_patch = monkeypatch.setattr

    def in_context(owner, name, run):
        def within(*args, **kwargs):
            context.append(1)
            try:
                return run(*args, **kwargs)
            finally:
                context.clear()

        set_patch(owner, name, within)

    subclass.monkeypatch = SimpleNamespace(setattr=in_context)
    assert subclass.error(forward, engine=InContext) == ""


def test_a_copy_is_of_its_originals_class_and_keeps_shared_tensors_shared():
    """vLLM's __new__ makes an object of the class registered in its place."""

    class Parameter(torch.nn.Parameter):
        def __new__(cls, data, *, loader):
            return super().__new__(cls, data, False)

        def __init__(self, data, *, loader):
            self.loader = loader

    class Replacement(torch.nn.Module):
        pass

    class Layer(torch.nn.Module):
        def __new__(cls):
            return super().__new__(Replacement)

    layer = object.__new__(Layer)
    torch.nn.Module.__init__(layer)
    layer.weight = Parameter(torch.ones(2), loader="loader")
    with check._copied_as_they_are():
        copied, weight = copy.deepcopy((layer, layer.weight))
    assert type(copied) is Layer and type(weight) is Parameter and weight.loader == "loader"
    assert copied.weight is weight and weight is not layer.weight


def die() -> None:
    os._exit(1)


@needs_gpu
def test_a_process_that_dies_does_not_stop_the_calls_after_it():
    process = check._EngineProcess("none")
    process.registration = lambda: setattr(process, "_processes", Processes([0], distributed=False))
    try:
        assert "died" in str(process.call(die))
        assert process.call(os.getpid) != os.getpid()
    finally:
        process.close()


def test_a_plugin_file_that_does_not_load_fails_and_the_others_are_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "ENGINES", ())
    (tmp_path / "missing").mkdir()
    (tmp_path / "missing" / "operator.py").write_text("")
    monkeypatch.setattr(check, "PLUGINS", tmp_path)
    (result,) = check.check()
    assert result.name == "aklr.plugins.missing.operator" and result.passed is False
