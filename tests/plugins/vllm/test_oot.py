# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the vLLM plugin checks before it registers a subclass with vLLM, on directories made up for the
test, each declaring a subclass of one of vLLM's activations; and a subclass of a layer of vLLM's
registered the same way. Run where vLLM is installed.
"""

import importlib
import re
import sys

import pytest

from aklr.plugins import declare
from aklr.plugins.vllm import custom_ops, oot
from aklr.plugins.vllm.pluggable_layers import VllmPluggableLayer
from tests.machine import needs_gpu

pytest.importorskip("vllm")

HEAD = (
    "from vllm.model_executor.layers import activation\n"
    "from vllm.model_executor.layers.linear import ReplicatedLinear\n"
    "from aklr.plugins.vllm.custom_ops import vllm_custom_op\n\n\n"
)


ACTIVATION = "vllm.model_executor.layers.activation"


def subclass(
    target: str,
    parent: str | None = None,
    version: str = ">=0",
    forward: str = "self, x",
    module: str | None = ACTIVATION,
    method: str = "forward",
) -> str:
    """The source of a custom_op.py: a subclass of vLLM's parent declared for the class target of module,
    its method taking the parameters forward. Without a module the class is declared by its name alone.
    """
    full = f"{module}.{target}" if module else target
    return HEAD + (
        f'@vllm_custom_op(target="{full}", version="{version}")\n'
        f"class Ours({parent or 'activation.' + target}):\n"
        f"    def {method}({forward}):\n"
        f"        return None\n"
    )


@pytest.fixture
def register(tmp_path, monkeypatch, logged):
    """Registers the directories given, each by its name the source of its custom_op.py, None for a
    directory without one, as custom_ops/'s are registered, and gives what vLLM then has registered, by
    vLLM's class, and the lines logged.
    """
    root = tmp_path.with_name(f"{tmp_path.name}_ops")

    def register(directories: dict[str, str | None]) -> tuple[dict[str, type], list[str]]:
        from vllm.model_executor.custom_op import CustomOp, op_registry_oot

        root.mkdir()
        (root / "__init__.py").write_text("")
        for name, source in directories.items():
            (root / name).mkdir()
            (root / name / "__init__.py").write_text("")
            if source is not None:
                (root / name / "custom_op.py").write_text(source)
        monkeypatch.syspath_prepend(root.parent)
        importlib.import_module(root.name)
        declared = declare.gather(
            root.name, "custom_op", "vllm", custom_ops._declared, lambda one: one.cls.__module__
        )
        oot.register_declared(declared, CustomOp, "forward_native")
        return dict(op_registry_oot), logged

    yield register
    for name in [name for name in sys.modules if name.split(".")[0] == root.name]:
        del sys.modules[name]


def test_a_subclass_is_registered_under_the_name_of_vllms_class(register, vllm_config):
    from vllm.model_executor.layers.activation import MulAndSilu

    registered, logged = register({"mul_and_silu": subclass("MulAndSilu")})
    (ours,) = registered.values()
    assert list(registered) == ["MulAndSilu"] and issubclass(ours, MulAndSilu)
    assert type(MulAndSilu()) is ours
    assert ours.name == MulAndSilu.name == "mul_and_silu"
    assert logged == [f"{ours.__module__}:Ours serves vllm.model_executor.layers.activation.MulAndSilu"]


@pytest.mark.parametrize("method", ["forward", "forward_native", "forward_cuda"])
def test_which_method_of_vllms_class_a_subclass_overrides_is_its_own_choice(register, vllm_config, method):
    registered, _ = register({"mul_and_silu": subclass("MulAndSilu", method=method)})
    assert list(registered) == ["MulAndSilu"]


@pytest.mark.parametrize(
    ("source", "error"),
    [
        # forward's parameters are not those of vLLM's forward_native
        (
            subclass("MulAndSilu", forward="self, x, scale"),
            f"Ours.forward takes (x, scale), {ACTIVATION}.MulAndSilu",
        ),
        # named by its name alone
        (subclass("MulAndSilu", module=None), "MulAndSilu is not a class of vLLM's"),
        # a layer class, which pluggable_layers/ is for
        (
            subclass(
                "ReplicatedLinear", parent="ReplicatedLinear", module="vllm.model_executor.layers.linear"
            ),
            "ReplicatedLinear is no CustomOp",
        ),
        # the class another directory declares too
        (subclass("NewGELU"), ".failing.custom_op:Ours"),
        # custom_op.py does not import
        ("import no_such_module\n", "No module named 'no_such_module'"),
        # what every plugin's module checks alike (tests/plugins/test_declare.py): no subclass of the class
        (
            subclass("MulAndSilu", parent="activation.NewGELU"),
            f"is not a subclass of {ACTIVATION}.MulAndSilu",
        ),
    ],
)
def test_what_fails_a_check_raises_and_nothing_is_registered(register, source, error):
    from vllm.model_executor.custom_op import op_registry_oot

    directories = {"first": subclass("NewGELU"), "failing": source, "last": subclass("FastGELU")}
    with pytest.raises((ValueError, ImportError, RuntimeError), match=re.escape(error)):
        register(directories)
    assert not op_registry_oot


def test_a_subclass_for_another_vllm_is_left_out_and_may_declare_the_class_of_another(register):
    old = subclass("NewGELU", version="==0.0.1")
    registered, logged = register({"old": old, "new": subclass("NewGELU"), "last": subclass("FastGELU")})
    assert sorted(registered) == ["FastGELU", "NewGELU"]
    (line,) = [line for line in logged if "is not served" in line]
    assert "old" in line and "is not ==0.0.1" in line
    assert registered["NewGELU"].__module__.endswith(".new.custom_op")


def test_a_file_whose_classes_are_each_defined_under_another_vllm_is_left_out(register):
    """A class of vLLM's that a later vLLM has elsewhere is imported under the vLLM it is there in, and
    the subclass defined with it: with another vLLM the file declares nothing, and still imports.
    """
    other = (
        "from aklr.core.platform.versions import unsatisfied_requirements\n"
        "from aklr.plugins.vllm.custom_ops import vllm_custom_op\n\n"
        'if not unsatisfied_requirements({"vllm": "==0.0.1"}):\n'
        "    from vllm.where_it_was_then import NewGELU\n\n"
        '    @vllm_custom_op(target="vllm.where_it_was_then.NewGELU", version="==0.0.1")\n'
        "    class Ours(NewGELU):\n"
        "        pass\n"
    )
    registered, logged = register({"other": other, "last": subclass("FastGELU")})
    assert list(registered) == ["FastGELU"]
    (line,) = [line for line in logged if "is not served" in line]
    assert "other.custom_op" in line and "declares nothing for vllm" in line


def test_a_class_another_plugin_has_registered_raises_and_names_the_way_to_choose(register):
    from vllm.model_executor.custom_op import CustomOp, op_registry_oot
    from vllm.model_executor.layers.activation import NewGELU

    @CustomOp.register_oot(name="NewGELU")
    class Theirs(NewGELU):
        pass

    with pytest.raises(ValueError, match=r"another plugin has a class for NewGELU too.*Theirs.*VLLM_PLUGINS"):
        register({"first": subclass("NewGELU"), "last": subclass("FastGELU")})
    assert op_registry_oot == {"NewGELU": Theirs}


def test_a_directory_without_the_file_is_passed_over(register):
    registered, logged = register({"first": subclass("NewGELU"), "empty": None})
    assert list(registered) == ["NewGELU"] and len(logged) == 1


@needs_gpu  # vLLM's group of a model's GPUs
def test_a_subclass_of_a_layer_is_built_where_vllm_builds_the_layer(one_gpu, logged):
    from vllm.model_executor.custom_op import PluggableLayer
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

    class Ours(GateLinear):
        def forward(self, x):
            return None

    target = "vllm.model_executor.layers.fused_moe.router.gate_linear.GateLinear"
    declared = VllmPluggableLayer(target=target, cls=Ours, version=">=0")
    oot.register_declared([declared], PluggableLayer, "forward")
    assert type(GateLinear(64, 8)) is Ours
    (line,) = logged
    assert line.endswith(f"Ours serves {target}")
