# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Exercise the plugin source lint on source fragments. No torch, engine or GPU is required."""

from pathlib import Path

import pytest

from scripts.lint import check_plugin_sources as sources

PLUGINS = Path("aklr/plugins")
VLLM_OP = PLUGINS / "vllm/custom_ops/act/custom_op.py"
VLLM_LIST = PLUGINS / "vllm/PLUGIN_LIST.md"
VLLM_TABLE = "| vLLM 的算子类 | 所在文件 | 重点模型 | 算子目录 |\n|---|---|---|---|\n"
VLLM_ROW = "| `Act` | `layers/act.py` |  | `custom_ops/act/` |"
VLLM_DECL = '@vllm_custom_op(target="vllm.layers.act.Act", version="==1")\nclass AklrAct(Act):\n    pass\n'

# Each module: its declaration file and source, and the registration table of its engine's catalog
MODULES = {
    "aiter": (
        "aiter/demo/operator.py",
        '@aiter_op(target="demo", op_version=2, version=">=1")\nclass Demo(Operator):\n    requires = {}',
        "| aiter 的函数 | 所在文件 | op 和版本 | SGLang | vLLM | 重点模型 | 算子目录 |\n"
        "|---|---|---|---|---|---|---|\n"
        "| `demo_fn` | `demo.py` | `demo@2` | ✓ |  |  | `demo/` |",
    ),
    "sglang/kernels": (
        "sglang/kernels/ops/demo/operator.py",
        '@sgl_kernel(target="sglang.kernels.ops.ops.demo.run", version="==1")\n'
        'class Run(Operator):\n    name = "sglang.run@1"\n    requires = {}',
        "| SGLang 的函数 | 重点模型 | 算子 | 算子目录 |\n|---|---|---|---|\n"
        "| `sglang.kernels.ops.ops.demo.run` | | `sglang.run@1` | `kernels/ops/demo/` |",
    ),
    "sglang/layers": (
        "sglang/layers/act/layer.py",
        '@sgl_layer(target="sglang.srt.layers.act.Act", version="==1")\nclass AklrAct(Act): pass',
        "| SGLang 的类 | 重点模型 | 算子 | 算子目录 |\n|---|---|---|---|\n"
        "| `sglang.srt.layers.act.Act` | | `sglang.act@1` | `layers/act/` |",
    ),
    "sglang/models": (
        "sglang/models/demo/model.py",
        '@sgl_model(architecture="DemoForCausalLM", version="==1")\nclass DemoForCausalLM(Base): pass',
        "| 架构名 | 模型 | 模型目录 |\n|---|---|---|\n| `DemoForCausalLM` | Demo | `models/demo/` |",
    ),
    "sglang/monokernels": (
        "sglang/monokernels/demo/__init__.py",
        'sgl_monokernel(package=__name__, architecture="DemoForCausalLM", model_type="demo", version="==1")',
        "| 架构名 | 模型 | 模型目录 |\n|---|---|---|\n| `DemoForCausalLM` | Demo | `monokernels/demo/` |",
    ),
    "vllm/custom_ops": ("vllm/custom_ops/act/custom_op.py", VLLM_DECL, VLLM_TABLE + VLLM_ROW),
    "vllm/pluggable_layers": (
        "vllm/pluggable_layers/linear/pluggable_layer.py",
        '@vllm_pluggable_layer(target="vllm.layers.linear.Linear", version="==1")\n'
        "class AklrLinear(Linear): pass",
        "| vLLM 的层类 | 所在文件 | 重点模型 | 算子目录 |\n|---|---|---|---|\n"
        "| `Linear` | `layers/linear.py` |  | `pluggable_layers/linear/` |",
    ),
    "vllm/models": (
        "vllm/models/demo/model.py",
        '@vllm_model(architecture="DemoForCausalLM", version="==1")\nclass AklrDemo(Base): pass',
        "| 架构名 | 模型 | vLLM 的模型类 | 模型目录 |\n|---|---|---|---|\n"
        "| `DemoForCausalLM` | Demo | `Demo`, `demo.py` | `models/demo/` |",
    ),
}


# The operators a module's catalog row names, where they are not in its declaring file
OPERATORS = {
    "sglang/layers": {
        PLUGINS / "sglang/layers/act/operator.py": 'class Act(Operator):\n    name = "sglang.act@1"'
    }
}


def catalog(path: str) -> Path:
    return PLUGINS / path.split("/")[0] / "PLUGIN_LIST.md"


@pytest.mark.parametrize("module", MODULES)
def test_each_declaration_has_one_catalog_row(module):
    path, code, table = MODULES[module]
    assert not sources.check({PLUGINS / path: code, catalog(path): table} | OPERATORS.get(module, {}))
    assert sources.check_plugin_list({PLUGINS / path: code, catalog(path): ""})
    assert sources.check_plugin_list({catalog(path): table})
    assert sources.check_plugin_list(
        {PLUGINS / path: code, catalog(path): table + "\n" + table.splitlines()[-1]}
    )


def test_catalog_row_names_the_declaring_directory():
    other_directory = VLLM_TABLE + VLLM_ROW.replace("act/`", "other/`")
    other_file = VLLM_TABLE + VLLM_ROW.replace("act.py", "other.py")
    assert sources.check_plugin_list({VLLM_OP: VLLM_DECL, VLLM_LIST: other_directory})
    assert sources.check_plugin_list({VLLM_OP: VLLM_DECL, VLLM_LIST: other_file})


def test_tables_other_than_registration_and_block_tables_are_ignored():
    candidates = "| vLLM 的算子类 | 所在文件 | `forward` 的参数 | 重点模型 |\n|---|---|---|---|\n"
    candidates += "| `GELU` | `a.py` | `x` | |"
    assert not sources.check_plugin_list({VLLM_LIST: candidates})


SGL_LIST = PLUGINS / "sglang/PLUGIN_LIST.md"
KERNEL_OP = PLUGINS / "sglang/kernels/ops/demo/operator.py"
KERNEL_TABLE = MODULES["sglang/kernels"][2]
LAYER_DECL = (PLUGINS / "sglang/layers/act/layer.py", MODULES["sglang/layers"][1])


@pytest.mark.parametrize(
    "files",
    [
        {
            KERNEL_OP: MODULES["sglang/kernels"][1],
            SGL_LIST: KERNEL_TABLE.replace("sglang.run@1", "sglang.other@1"),
        },
        {KERNEL_OP: MODULES["sglang/kernels"][1], SGL_LIST: KERNEL_TABLE.replace("`sglang.run@1`", "")},
        {LAYER_DECL[0]: LAYER_DECL[1], SGL_LIST: MODULES["sglang/layers"][2]},
        {
            LAYER_DECL[0]: LAYER_DECL[1],
            SGL_LIST: MODULES["sglang/layers"][2],
            PLUGINS / "sglang/layers/act/operator.py": 'class Act(Operator):\n    name = "sglang.other@1"',
        },
    ],
)
def test_a_catalog_row_names_the_operators_of_its_directory(files):
    assert any("operator" in error for error in sources.check_plugin_list(files))


MOE = PLUGINS / "vllm/models/demo/layers/moe/operator.py"
BLOCKS = "| 块 | 算子 | 算子目录 |\n|---|---|---|\n| MoE | `vllm.moe@1` | `models/demo/layers/moe/` |"
MOE_OP = 'class Moe(Operator):\n    name = "vllm.moe@1"\n'


@pytest.mark.parametrize(
    "files",
    [
        {VLLM_LIST: BLOCKS},
        {VLLM_LIST: BLOCKS, MOE: MOE_OP.replace("vllm.moe@1", "vllm.other@1")},
        {VLLM_LIST: BLOCKS, MOE: MOE_OP + MOE_OP.replace("Moe", "Dense").replace("moe@1", "dense@1")},
        {VLLM_LIST: "", MOE: MOE_OP},
        {
            VLLM_LIST: BLOCKS,
            MOE: MOE_OP,
            MOE.parent.with_name("head") / "operator.py": MOE_OP.replace("moe", "head"),
        },
    ],
)
def test_block_tables_list_each_operator_of_a_models_directory(files):
    assert sources.check_plugin_list(files)
    assert not sources.check_plugin_list({VLLM_LIST: BLOCKS, MOE: MOE_OP})


def test_a_catalog_row_may_list_several_aiter_ops():
    path = PLUGINS / "aiter/mhc/operator.py"
    body = "(Operator):\n    requires = {}\n"
    post = f'@aiter_op(target="mhc_post", op_version=1, version=">=1")\nclass Post{body}'
    pre = f'@aiter_op(target="mhc_pre", op_version=1, version=">=1")\nclass Pre{body}'
    header = MODULES["aiter"][2].splitlines()[:2]
    table = "\n".join([*header, "| `mhc` | `ops/mhc.py` | `mhc_post@1`、`mhc_pre@1` | ✓ | ✓ |  | `mhc/` |"])
    assert not sources.check({path: post + pre, catalog("aiter"): table})
    assert sources.check_plugin_list({path: post, catalog("aiter"): table})


def test_duplicate_declarations_need_different_versions():
    other = VLLM_DECL.replace("==1", "==2")
    assert not sources.check({VLLM_OP: VLLM_DECL + other, VLLM_LIST: VLLM_TABLE + VLLM_ROW})
    assert sources.check_declarations({VLLM_OP: VLLM_DECL + VLLM_DECL})


@pytest.mark.parametrize(
    ("first", "second", "overlap"),
    [
        (">=1", ">=2", True),
        (">=1.0.dev1,<1.0.dev5", "!=1.0.dev1", True),
        ("~=1.0", "==1.5", True),
        ("==1.*", ">1.5,<2", True),
        (">1", "<1.0.1", True),
        ("==1", "==2", False),
        ("<2", ">=2", False),
        ("==1.*", ">=2", False),
        ("===local", ">=1", False),
    ],
)
def test_registrations_need_disjoint_versions(first, second, overlap):
    code = VLLM_DECL.replace("==1", first) + VLLM_DECL.replace("==1", second)
    assert bool(sources.check_declarations({VLLM_OP: code})) is overlap


AITER_OP = PLUGINS / "aiter/demo/operator.py"
AITER_LIST = MODULES["aiter"][2]


def aiter_operator(requires: str) -> str:
    declaration = '@aiter_op(target="demo", op_version=2, version=">=1")\n'
    return f"{declaration}class Demo(Operator):\n    requires = {requires}\n"


@pytest.mark.parametrize(
    ("first", "second", "overlap"),
    [
        ('{"aiter": ">=1"}', '{"aiter": ">=2"}', True),
        ('{"aiter": "==1"}', '{"aiter": "==2"}', False),
        ('{"triton": "<3"}', '{"triton": ">=3"}', False),
    ],
)
def test_operator_requirements_narrow_registrations(first, second, overlap):
    errors = sources.check_declarations({AITER_OP: aiter_operator(first) + aiter_operator(second)})
    assert bool(errors) is overlap
    annotated = aiter_operator(first).replace("requires =", "requires: dict[str, str] =")
    assert bool(sources.check_declarations({AITER_OP: annotated + aiter_operator(second)})) is overlap


@pytest.mark.parametrize("requires", ["REQUIRES", '{"aiter": ">=1"} | EXTRA', '{"aiter": ">>1"}'])
def test_operator_requirements_are_literals(requires):
    errors = sources.check_declarations({AITER_OP: aiter_operator(requires)})
    assert any("requires" in error for error in errors)
    no_requires = aiter_operator("{}").replace("    requires = {}\n", "    pass\n")
    assert any("requires" in error for error in sources.check_declarations({AITER_OP: no_requires}))


@pytest.mark.parametrize(
    "files",
    [
        {VLLM_OP: VLLM_DECL.replace('"==1"', '">>1"'), VLLM_LIST: VLLM_TABLE + VLLM_ROW},
        {VLLM_OP: VLLM_DECL.replace('"==1"', "1"), VLLM_LIST: VLLM_TABLE + VLLM_ROW},
        {VLLM_OP: VLLM_DECL.replace('"==1"', "{[]: 1}"), VLLM_LIST: VLLM_TABLE + VLLM_ROW},
        {VLLM_OP: "@vllm_custom_op(\n"},
        {
            VLLM_OP: VLLM_DECL,
            VLLM_LIST: "| vLLM 的算子类 | 算子目录 |\n|---|---|\n| `Act` | `custom_ops/act/` |",
        },
        {catalog("aiter"): "| aiter 的函数 | 算子目录 |\n|---|---|\n| `demo` | `demo/` |"},
        {
            VLLM_OP: VLLM_DECL,
            VLLM_LIST: VLLM_TABLE + VLLM_ROW + "\n| `Ghost` | `layers/ghost.py` |  | `custom_op/ghost/` |",
        },
        {
            PLUGINS / "vllm/pluggable_layers/linear/pluggable_layer.py": MODULES["vllm/pluggable_layers"][1],
            VLLM_LIST: VLLM_TABLE + "| `Linear` | `layers/linear.py` |  | `pluggable_layers/linear/` |",
        },
    ],
)
def test_malformed_declarations_and_catalogs_are_reported(files):
    assert sources.check(files)


HELPER = PLUGINS / "vllm/custom_ops/act/common.py"


@pytest.mark.parametrize(
    ("reference", "files"),
    [
        ("from .common import pack", {HELPER: "import vllm"}),
        ("from . import common", {HELPER: "from .baseline import Native"}),
        ("from .common import pack", {HELPER: "import torch\ndef pack(x):\n    return torch.ops.aiter.f(x)"}),
        (
            "from .common import pack",
            {HELPER: "from .deeper import pack", HELPER.with_name("deeper.py"): "import aiter"},
        ),
        ("from .tools.common import pack", {HELPER.parent / "tools/__init__.py": "import vllm"}),
        ("import importlib\nimportlib.import_module('.common', __package__)", {HELPER: "import vllm"}),
    ],
)
def test_reference_helpers_use_independent_pytorch(reference, files):
    errors = sources.check_reference_independence({REFERENCE: reference} | files)
    assert any(error.startswith(tuple(map(str, files))) for error in errors)


def test_reference_helpers_imported_by_package_name_are_checked():
    reference = "from aklr.plugins.vllm.custom_ops.act.common import pack"
    assert sources.check_reference_independence({REFERENCE: reference, HELPER: "import vllm"})
    assert not sources.check({REFERENCE: reference, HELPER: "import torch"})


def test_reference_helpers_may_import_each_other_with_pytorch():
    baseline = "from .common import pack\ndef run():\n    import vllm"
    helpers = {HELPER: "import torch\nfrom . import reference", REFERENCE.with_name("baseline.py"): baseline}
    assert not sources.check({REFERENCE: "from .common import pack"} | helpers)
    block = {
        PLUGINS / "vllm/models/a/layers/moe/reference.py": "from ...common import pack",
        PLUGINS / "vllm/models/a/common.py": "import torch",
    }
    assert not sources.check(block)


def test_vllm_replaces_classes_by_name():
    other = PLUGINS / "vllm/custom_ops/other_act/custom_op.py"
    code = VLLM_DECL.replace("layers.act.Act", "other.Act")
    rows = VLLM_ROW + "\n| `Act` | `other.py` |  | `custom_ops/other_act/` |"
    assert not sources.check_plugin_list({VLLM_OP: VLLM_DECL, other: code, VLLM_LIST: VLLM_TABLE + rows})
    assert sources.check_declarations({VLLM_OP: VLLM_DECL, other: code})


def test_vllm_custom_ops_and_pluggable_layers_share_class_names():
    layer = PLUGINS / "vllm/pluggable_layers/act/pluggable_layer.py"
    code = VLLM_DECL.replace("vllm_custom_op", "vllm_pluggable_layer").replace("layers.act", "other")
    rows = VLLM_ROW + "\n\n| vLLM 的层类 | 所在文件 | 重点模型 | 算子目录 |\n|---|---|---|---|\n"
    rows += "| `Act` | `other.py` |  | `pluggable_layers/act/` |"
    catalog = {VLLM_LIST: VLLM_TABLE + rows}
    assert sources.check_declarations({VLLM_OP: VLLM_DECL, layer: code})
    assert not sources.check({VLLM_OP: VLLM_DECL, layer: code.replace("==1", "==2")} | catalog)


@pytest.mark.parametrize(
    "path",
    [
        "vllm/custom_ops/act/layer.py",
        "vllm/pluggable_layers/act/custom_op.py",
        "vllm/custom_ops/custom_op.py",
        "sglang/layers/act/custom_op.py",
    ],
)
def test_declarations_stay_in_their_module_file(path):
    errors = sources.check_declarations({PLUGINS / path: VLLM_DECL})
    assert any("declare" in error for error in errors)


def test_declaration_names_must_be_literals():
    constant = 'TARGET = "vllm.layers.act.Act"\n' + VLLM_DECL.replace('"vllm.layers.act.Act"', "TARGET")
    assert not sources.check({VLLM_OP: constant, VLLM_LIST: VLLM_TABLE + VLLM_ROW})
    computed = VLLM_DECL.replace('"vllm.layers.act.Act"', 'PREFIX + ".Act"')
    assert any("literal" in error for error in sources.check_declarations({VLLM_OP: computed}))


REFERENCE = PLUGINS / "vllm/custom_ops/act/reference.py"


@pytest.mark.parametrize(
    "dependency",
    [
        "import vllm",
        "from .baseline import Native",
        "from . import impls",
        "from ...shared import f",
        "import numpy as np",
        "from aklr.core.runtime import select",
        "from aklr.plugins.vllm.custom_ops.act.baseline import Native",
        "torch.ops.aiter.foo(x)",
        "from torch.ops import aiter",
        "from torch import ops as custom\n    custom.aiter.foo(x)",
        "import torch as t\n    t.ops.vllm.add(x)",
        "import importlib\n    importlib.import_module('vllm')",
        "__import__('aiter')",
        "import ctypes",
        "torch.utils.cpp_extension.load_inline(name, source)",
        "from torch.library import custom_op",
        "torch.compile(run)(x)",
        "getattr(torch.ops, 'aiter').f(x)",
        "getattr(torch.ops, name).f(x)",
        "compile('x', 'x', 'exec')",
        "import torch._dynamo",
        "torch._C._nn.linear(x)",
        "ops = torch.ops\n    ops.aiter.foo(x)",
        "ops = torch.ops\n    ops.aiter.foo(x)\n    ops = torch.nn",
        "t = torch\n    t._C._nn.linear(x)",
        "import os\n    os.system('x')",
        "import pickle",
    ],
)
def test_reference_uses_independent_pytorch(dependency):
    code = "import torch\ndef run(x):\n    " + dependency
    assert sources.check_reference_independence({REFERENCE: code})
    assert not sources.check_reference_independence({REFERENCE.with_name("baseline.py"): code})


def test_reference_allows_standard_library_pytorch_and_operator_api():
    code = """from typing import Any
import torch
import torch.distributed as dist
from aklr.core.operator import Reference
from .common import pack
import math
from collections.abc import Sequence
ops = torch.ops
def run(x: Any):
    add = getattr(torch.ops, "aten").add
    return add(torch.nn.functional.gelu(x), torch.ops.prims.convert_element_type(x)) * math.pi
def pack_all(ops):
    return ops.aiter
def gather(x):
    ops = pack(x)
    return ops.aiter
"""
    assert not sources.check({REFERENCE: code})


@pytest.mark.parametrize("name", ["baseline.py", "operator.py", "initializer.py", "reference.py"])
def test_operator_files_import_engines_when_used(name):
    path = REFERENCE.with_name(name)
    assert sources.check_lazy_engine_imports({path: "from aiter.ops import mla"})
    assert not sources.check_lazy_engine_imports(
        {path.with_name("baseline.py"): "def run():\n    import vllm"}
    )


INITIALIZER = REFERENCE.with_name("initializer.py")


@pytest.mark.parametrize(
    "code",
    [
        "try:\n    import sglang\nexcept ImportError:\n    pass",
        "if True:\n    import vllm",
        "with open('x'):\n    import aiter",
        "class Op:\n    import aiter",
        "import sgl_kernel",
        "import triton.language as tl",
        "from flashinfer import sampling",
        "import importlib\nengine = importlib.import_module('sglang')",
        "def run(x=__import__('aiter')):\n    pass",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    pass\nelse:\n    import vllm",
        "from typing import TYPE_CHECKING\nimport vllm\nif TYPE_CHECKING:\n    pass",
        "if not TYPE_CHECKING:\n    import vllm",
    ],
)
def test_operator_files_load_without_engines_or_their_libraries(code):
    assert sources.check_lazy_engine_imports({INITIALIZER: code})


@pytest.mark.parametrize(
    "load",
    [
        "from .common import pack",
        "from . import common",
        "from aklr.plugins.vllm.custom_ops.act.common import pack",
        "import importlib\nimportlib.import_module('.common', __package__)",
        "from importlib import import_module\nimport_module('aklr.plugins.vllm.custom_ops.act.common')",
        "__import__('aklr.plugins.vllm.custom_ops.act.common')",
    ],
)
def test_files_an_operator_loads_import_no_engine_when_loaded(load):
    errors = sources.check_lazy_engine_imports({INITIALIZER: load, HELPER: "import vllm"})
    assert any(error.startswith(str(HELPER)) for error in errors)


@pytest.mark.parametrize(
    "package", [INITIALIZER.with_name("__init__.py"), PLUGINS / "vllm/custom_ops/__init__.py"]
)
def test_packages_an_operator_loads_in_import_no_engine_when_loaded(package):
    errors = sources.check_lazy_engine_imports({INITIALIZER: "import torch", package: "import vllm"})
    assert any(error.startswith(str(package)) for error in errors)


def test_operator_files_import_the_standard_library_torch_and_aklr_when_loaded():
    code = """from __future__ import annotations
import json
import typing
import typing as t
from typing import TYPE_CHECKING
import torch
import torch.distributed as dist
from aklr.core.operator import Operator
from aklr.plugins.vllm.custom_ops import vllm_custom_op
from .common import pack
if TYPE_CHECKING:
    import vllm
if typing.TYPE_CHECKING:
    from .typed import Engine
if t.TYPE_CHECKING:
    import aiter
def run():
    import vllm
    import triton
"""
    adapter = REFERENCE.with_name("custom_op.py")
    files = {
        INITIALIZER: code,
        HELPER: "import torch",
        HELPER.with_name("typed.py"): "import vllm",
        adapter: "import vllm",
        REFERENCE.parent / "other.py": "import vllm",
    }
    assert not sources.check_lazy_engine_imports(files)


OTHER = PLUGINS / "vllm/custom_ops/other/common.py"
GEMM = PLUGINS / "sglang/kernels/gemm/operator.py"
MXFP8 = PLUGINS / "sglang/kernels/gemm/mxfp8/operator.py"


@pytest.mark.parametrize(
    ("path", "code"),
    [
        (REFERENCE.with_name("custom_op.py"), "from aklr.plugins.vllm.custom_ops.other.common import f"),
        (
            REFERENCE.with_name("baseline.py"),
            "def run():\n    from aklr.plugins.vllm.custom_ops.other import common",
        ),
        (REFERENCE.with_name("baseline.py"), "from ..other.common import f"),
        (REFERENCE.with_name("baseline.py"), "import aklr.plugins.vllm.custom_ops.other"),
        (PLUGINS / "vllm/models/a/model.py", "from aklr.plugins.vllm.models.b.moe.reference import R"),
        (MXFP8, "from aklr.plugins.sglang.kernels.gemm.operator import Gemm"),
        (GEMM, "from .mxfp8.reference import R"),
        (
            REFERENCE.with_name("baseline.py"),
            "import importlib\ndef run():\n    importlib.import_module('..other.common', __package__)",
        ),
        (REFERENCE.with_name("baseline.py"), "__import__('aklr.plugins.vllm.custom_ops.other.common')"),
        (Path("aklr/core/runtime/x.py"), "from aklr.plugins.vllm.custom_ops.other.common import f"),
        (Path("aklr/evaluation/x.py"), "import aklr.plugins.vllm.models.b.model"),
    ],
)
def test_a_directory_imports_no_other_operators_or_models_directory(path, code):
    units = {OTHER: "", PLUGINS / "vllm/models/b/model.py": "", GEMM: "", MXFP8: ""}
    assert sources.check_unit_boundaries(units | {path: code})


# two units of each module, a file of each
UNITS = {
    "aiter": ("mla/reference.py", "ops/topk/reference.py"),
    "sglang/kernels": ("attention/dsa/reference.py", "gemm/reference.py"),
    "sglang/layers": ("activation/reference.py", "linear/reference.py"),
    "sglang/models": ("glm53/model.py", "kimi/layers/moe/reference.py"),
    "sglang/monokernels": ("glm53/spec.py", "kimi/layers/reference.py"),
    "vllm/custom_ops": ("activation/reference.py", "layernorm/reference.py"),
    "vllm/pluggable_layers": ("gate_linear/reference.py", "linear/reference.py"),
    "vllm/models": ("glm53/model.py", "kimi/layers/moe/reference.py"),
}
UNIT_FILES = [PLUGINS / module / file for module, files in UNITS.items() for file in files]


def imports(path: Path) -> str:
    return "import " + ".".join(path.with_suffix("").parts)


def tree_with(path: Path, code: str) -> dict[Path, str]:
    operators = {file.with_name("operator.py"): "" for file in UNIT_FILES if file.name == "reference.py"}
    return dict.fromkeys(UNIT_FILES, "") | operators | {path: code}


@pytest.mark.parametrize("path", UNIT_FILES, ids=str)
def test_no_unit_of_any_module_imports_any_other(path):
    others = [other for other in UNIT_FILES if other != path]
    errors = sources.check_unit_boundaries(tree_with(path, "\n".join(map(imports, others))))
    assert len(errors) == len(others)


def test_every_directory_in_the_plugin_lists_is_covered():
    """An import between any two of the directories listed is refused, unless they are of one model."""
    catalogs = [PLUGINS / engine / "PLUGIN_LIST.md" for engine in ("aiter", "sglang", "vllm")]
    listed = {row.path for path in catalogs for row in sources._table_rows(path, path.read_text())}
    assert listed
    files = {directory / "operator.py": "" for directory in listed}
    units = sources._units(files)
    for directory in listed:
        own = sources._unit_of(directory, units)
        others = [other for other in listed if sources._unit_of(other, units) != own]
        code = "\n".join(imports(other / "operator.py") for other in others)
        errors = sources.check_unit_boundaries(files | {directory / "reference.py": code})
        assert len(errors) == len(others), directory


@pytest.mark.parametrize("module", UNITS)
def test_of_its_module_a_unit_imports_the_declaring_function_alone(module):
    own, package = PLUGINS / module / UNITS[module][0], ".".join((PLUGINS / module).parts)
    declares_with = sources.layout.MODULES[str(PLUGINS / module)].declares_with
    assert not sources.check_unit_boundaries(tree_with(own, f"from {package} import {declares_with}"))
    for code in (
        f"from {package} import pack",  # written in the module's __init__.py
        f"from {package} import {declares_with}, pack",
        f"from {package} import *",
        f"import {package}",
        f"from {package}.common import pack",
        f"def run():\n    from {package} import common",
    ):
        assert len(sources.check_unit_boundaries(tree_with(own, code))) == 1, code


@pytest.mark.parametrize(
    "code",
    [
        "from aklr.plugins import declare",
        "from aklr import plugins",
        "from aklr.plugins.vllm import oot",
        "from aklr.plugins.vllm.custom_ops import vllm_custom_op",
        "from aklr.plugins.sglang.monokernels.choose import choose_kernels",
        "from ..common import pack",
    ],
)
def test_a_unit_imports_nothing_else_of_the_plugins(code):
    assert len(sources.check_unit_boundaries({PLUGINS / "vllm/models/glm53/model.py": code})) == 1


@pytest.mark.parametrize(
    ("code", "is_refused"),
    [
        ("import aklr.plugins.vllm.models.glm53.layers\naklr.plugins.vllm.models.common.pack(x)", True),
        ("import aklr\naklr.plugins.vllm.models.kimi.model.f(x)", True),
        ("import aklr as a\nmodels = a.plugins.vllm.models", True),
        ("import aklr.plugins.vllm.models.glm53.layers\naklr.plugins.vllm.models.glm53.layers.f(x)", False),
        ("import aklr.core.logger\naklr.core.logger.logger.info(x).aklr.plugins", False),
        ("aklr = make()\naklr.plugins.f(x)", False),
    ],
)
def test_a_unit_reaches_no_other_code_by_its_full_name(code, is_refused):
    errors = sources.check_unit_boundaries({PLUGINS / "vllm/models/glm53/model.py": code})
    assert bool(errors) == is_refused


def test_an_operator_imports_nothing_from_a_package_on_the_way_to_it():
    operator = PLUGINS / "aiter/ops/topk/operator.py"
    assert sources.check_unit_boundaries({operator: "from aklr.plugins.aiter.ops import pack"})
    assert sources.check_unit_boundaries({operator: "from .. import pack"})


@pytest.mark.parametrize("module", UNITS)
def test_a_modules_own_file_imports_no_unit(module):
    own = PLUGINS / module / UNITS[module][0]
    assert sources.check_unit_boundaries(tree_with(PLUGINS / module / "__init__.py", imports(own)))


@pytest.mark.parametrize(
    ("path", "code"),
    [
        ("mono/spec.py", "from aklr.plugins.vllm.models.glm53.layers.moe.reference import R"),
        ("layers/moe/layer.py", "from ...mono import spec"),
    ],
)
def test_a_vllm_models_mono_and_layers_do_not_depend_on_each_other(path, code):
    model = PLUGINS / "vllm/models/glm53"
    files = {model / "layers/moe/operator.py": "", model / "mono/embed/operator.py": "", model / path: code}
    assert len(sources.check_unit_boundaries(files)) == 1


MUSE = PLUGINS / "vllm/models/muse_spark"
FROM_MUSE = "from aklr.plugins.vllm.models.muse_spark"
MUSE_BLOCKS = dict.fromkeys(
    (MUSE / f"layers/{block}/operator.py" for block in ("moe", "moe_experts", "moe_front", "moe_tail")), ""
)


@pytest.mark.parametrize(
    ("file", "code"),
    [
        # as the first version of Muse Spark's blocks had them
        ("attention_tail/reference.py", f"{FROM_MUSE}.layers.moe_tail.reference import sum_over_ranks"),
        ("moe_front/reference.py", f"{FROM_MUSE}.layers.moe_tail.reference import check_on_every_rank"),
        ("moe/reference.py", f"{FROM_MUSE}.layers.moe_experts.reference import MuseSparkExpertsReference"),
        ("moe/baseline.py", f"{FROM_MUSE}.layers.moe_front.baseline import MuseSparkMoEBaseline"),
        ("moe/initializer.py", f"{FROM_MUSE}.layers.moe_front.initializer import router_and_pooler"),
        ("moe/operator.py", f"{FROM_MUSE}.layers.moe_experts.operator import WEIGHTS"),
        ("moe/baseline.py", "def run():\n    from ..moe_front import baseline"),
    ],
)
def test_a_block_imports_no_other_block_of_its_model(file, code):
    files = MUSE_BLOCKS | {MUSE / "layers/attention_tail/operator.py": "", MUSE / "layers" / file: code}
    (error,) = sources.check_unit_boundaries(files)
    assert file in error and "only a block's layer.py" in error


def test_a_layer_imports_other_blocks_and_a_block_its_models_shared_code():
    files = MUSE_BLOCKS | {
        MUSE / "layers/moe/layer.py": f"{FROM_MUSE}.layers.moe_tail.operator import MuseSparkMoETail",
        MUSE / "layers/moe/baseline.py": f"{FROM_MUSE}.tp_baseline import MuseSparkTpBaseline",
        MUSE / "layers/moe/operator.py": f"{FROM_MUSE}.layers.moe.reference import Reference",
        MUSE / "model.py": f"{FROM_MUSE}.layers.moe.layer import AklrMuseSparkMoE",
    }
    assert not sources.check_unit_boundaries(files)


def test_a_directory_imports_its_own_code_and_the_framework():
    adapter = "from aklr.plugins.vllm.custom_ops import vllm_custom_op\nfrom .common import f"
    block = "from aklr.plugins.vllm.models.a.common import f\nfrom ...shared import g"
    framework = "from aklr.plugins import declare\nfrom aklr.plugins.vllm import custom_ops"
    files = {
        REFERENCE.with_name("custom_op.py"): adapter,
        PLUGINS / "vllm/models/a/layers/moe/operator.py": block,
        PLUGINS / "vllm/models/a/model.py": "from aklr.plugins.vllm.models.a.layers.moe.operator import Moe",
        Path("aklr/evaluation/x.py"): framework,
        OTHER: "",
        GEMM: "",
        MXFP8: "from aklr.plugins.sglang.kernels import sgl_kernel",
    }
    assert not sources.check_unit_boundaries(files)


@pytest.mark.parametrize(
    ("path", "code"),
    [
        (LAYER_DECL[0], LAYER_DECL[1].replace("sglang.srt.layers.act", "sglang.srt.models.act")),
        (VLLM_OP, VLLM_DECL.replace('"vllm.layers', '"torch.nn')),
        (VLLM_OP, VLLM_DECL.replace("(Act)", "(Mixin, Act)")),
        (VLLM_OP, VLLM_DECL.replace("(Act)", "(Other)")),
        (VLLM_OP, VLLM_DECL.replace("(Act)", "")),
        (VLLM_OP, "from mypkg import Act\n" + VLLM_DECL),
        (VLLM_OP, "from .common import Act\n" + VLLM_DECL),
        (VLLM_OP, "import mypkg.act as act\n" + VLLM_DECL.replace("(Act)", "(act.Act)")),
        (
            VLLM_OP,
            'class Aklr(Act):\n    pass\nvllm_custom_op(target="vllm.layers.act.Act", version="==1")(Aklr)',
        ),
    ],
)
def test_a_subclass_declaration_names_an_engine_class_it_inherits_directly(path, code):
    assert any("inherit" in error or "target" in error for error in sources.check_declarations({path: code}))


@pytest.mark.parametrize("base", ["Act", "act.Act", "Base\nfrom vllm.layers.act import Act as Base"])
def test_a_subclass_may_name_its_engine_class_through_an_import(base):
    first, _, imports = base.partition("\n")
    code = imports + "\n" + VLLM_DECL.replace("(Act)", f"({first})")
    assert not sources.check_declarations({VLLM_OP: code})


def review_notes(source: str, capsys: pytest.CaptureFixture[str]) -> str:
    assert not sources.check_reference_independence({REFERENCE: source})
    return capsys.readouterr().err


def test_local_criterion_needs_an_explanation(capsys):
    custom = "rule = ToleranceCriterion(atol=.02, rtol=.01)"
    assert "review:" in review_notes(custom, capsys)
    assert not review_notes("# Matches the upstream BF16 contract.\n" + custom, capsys)
    assert not review_notes("rule = BF16_TOLERANCE", capsys)


def test_criterion_reason_can_cover_a_table_or_precede_a_class_constant(capsys):
    table = """# Source and roundoff for both dtypes
criteria = {
    dtype: ToleranceCriterion(atol=0, rtol=.01),
    other: ToleranceCriterion(atol=0, rtol=.02),
}
"""
    documented = '''class Ref:
    """The backend adds at least 3 dB of noise."""

    bound = SNRCriterion(min_db=20)
'''
    assert not review_notes(table + documented, capsys)


KERNEL_DECL = MODULES["sglang/kernels"][1]
NEXT_DECL = KERNEL_DECL.replace("==1", "==2").replace("class Run", "class Run2").replace("run@1", "run@2")
KERNEL_ROW = KERNEL_TABLE.splitlines()[-1]
NEXT_TABLE = KERNEL_TABLE + "\n" + KERNEL_ROW.replace("run@1", "run@2")


@pytest.mark.parametrize(
    "files",
    [
        {KERNEL_OP: f"{KERNEL_DECL}\n{NEXT_DECL}", SGL_LIST: NEXT_TABLE},
        {
            KERNEL_OP: f"{KERNEL_DECL}\n{NEXT_DECL}",
            SGL_LIST: KERNEL_TABLE.replace("`sglang.run@1`", "`sglang.run@1`、`sglang.run@2`"),
        },
        {KERNEL_OP: KERNEL_DECL.replace('"sglang.run@1"', "NAME") + '\nNAME = "sglang.run@1"'},
        {KERNEL_OP: KERNEL_DECL.replace('"sglang.run@1"', 'f"sglang.run@{VERSION}"')},
        {KERNEL_OP: 'VERSION: str = "==1"\n' + KERNEL_DECL.replace('"==1"', "VERSION")},
        {
            KERNEL_OP: "from aklr.plugins.sglang.kernels import sgl_kernel as serves\n@serves"
            + KERNEL_DECL[11:]
        },
        {SGL_LIST: KERNEL_TABLE.replace("ops/demo/`", "ops/demo`")},
        {SGL_LIST: KERNEL_TABLE.replace("`kernels/ops/demo/`", "[`kernels/ops/demo/`](kernels/ops/demo/)")},
        {SGL_LIST: KERNEL_TABLE.replace("| | `sglang.run", "| a \\| b | `sglang.run")},
        {SGL_LIST: "\n".join("  " + line for line in KERNEL_TABLE.splitlines())},
        {SGL_LIST: KERNEL_TABLE + "\n\n```\n" + KERNEL_TABLE.replace("demo", "example") + "\n```\n"},
        {SGL_LIST: KERNEL_TABLE + "\n\n<!--\n" + KERNEL_TABLE.replace("demo", "example") + "\n-->\n"},
        {
            KERNEL_OP.with_name("baseline.py"): "class B:\n    def run(self, sgl_model):\n"
            "        return sgl_model(1) + self.vllm_model(2)"
        },
        {
            KERNEL_OP.with_name(
                "baseline.py"
            ): "def run():\n    from vllm.zoo import vllm_model\n    vllm_model(1)"
        },
    ],
)
def test_right_declarations_and_catalogs_however_written_are_no_finding(files):
    assert not sources.check({KERNEL_OP: KERNEL_DECL, SGL_LIST: KERNEL_TABLE} | files)


def test_each_operator_served_under_one_name_is_in_the_catalog():
    files = {KERNEL_OP: f"{KERNEL_DECL}\n{NEXT_DECL}", SGL_LIST: KERNEL_TABLE}
    assert any("sglang.run@2" in error for error in sources.check_plugin_list(files))


def test_only_an_operators_name_belongs_in_a_block_table():
    helper = 'class Mode(Enum):\n    name = "fast"\nclass Layout:\n    name: str = "nd"\n'
    assert not sources.check_plugin_list({VLLM_LIST: BLOCKS, MOE: helper + MOE_OP})


def test_a_subclass_may_import_its_engine_class_from_a_module_that_hands_it_on():
    assert not sources.check_declarations({VLLM_OP: "from vllm.layers import Act\n" + VLLM_DECL})
    assert sources.check_declarations({VLLM_OP: "from vllm.layers import Other as Act\n" + VLLM_DECL})


@pytest.mark.parametrize(
    "code",
    [
        "from .shapes import baseline, impls",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from vllm import Config",
        "if __name__ == '__main__':\n    import vllm",
        "def run(x, compile=False):\n    return x if compile else -x",
        "def f(x):\n    compile = x + 1\n    return compile",
        "def eval(x):\n    return x\ndef run(x):\n    return eval(x)",
        "import re\nimport torch\nre.compile('x')\ntorch.nn.ReLU().eval()",
        "import torch\nadd = getattr(torch.ops.aten, name)",
        "import torch\nops, n = torch.ops, 1\nops.aten.add(x)",
    ],
)
def test_a_reference_that_computes_with_pytorch_is_no_finding(code):
    shapes = REFERENCE.with_name("shapes.py")
    assert not sources.check_reference_independence({REFERENCE: code, shapes: "def baseline(): ..."})


@pytest.mark.parametrize(
    "code",
    [
        "getattr(torch, 'ops').aiter.f(x)",
        "getattr(getattr(torch, 'ops'), 'aiter').f(x)",
        "getattr(torch.ops, 'aiter', None)",
        "ops, n = torch.ops, 1\nops.aiter.f(x)",
        "(ops := torch.ops).aiter.f(x)",
        "if (ops := torch.ops):\n    ops.aiter.f(x)",
        "f = eval\nf('x')",
        "from typing import TYPE_CHECKING\nif not TYPE_CHECKING:\n    import vllm",
    ],
)
def test_a_reference_reaches_no_other_code_through_another_name(code):
    assert sources.check_reference_independence({REFERENCE: "import torch\n" + code})


@pytest.mark.parametrize(
    "code",
    [
        "from typing import TYPE_CHECKING\nif not TYPE_CHECKING:\n    pass\nelse:\n    import vllm",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING and True:\n    import vllm",
        "TYPE_CHECKING = False\nif TYPE_CHECKING:\n    import vllm",
        "if __name__ == '__main__':\n    import vllm",
        "import aklr",
        "import importlib\nm = importlib.import_module(__package__ + '.reference')",
        "def make(engine=False):\n    if engine:\n        import vllm\nx = make()",
        "def make(x=1):\n    if x:\n        return 1\n    import vllm\nx = make()",
        "def make():\n    import vllm\n    yield 1\nx = make()",
        "def make():\n    import vllm\nclass A:\n    def run(self):\n        make()",
    ],
)
def test_a_file_that_loads_without_an_engine_is_no_finding(code):
    assert not sources.check_lazy_engine_imports({INITIALIZER: code})


@pytest.mark.parametrize(
    "code",
    [
        "def make():\n    import vllm\nx = make()",
        "def inner():\n    import vllm\ndef outer():\n    return inner()\nouter()",
        "from importlib import import_module as load\nload('vllm')",
        "import importlib as il\nil.import_module('vllm')",
        "import importlib\nimportlib.import_module(name='vllm')",
        "import importlib\nimportlib.import_module('.layers', 'vllm')",
    ],
)
def test_an_engine_a_file_loads_through_a_call_is_found(code):
    assert sources.check_lazy_engine_imports({INITIALIZER: code})
