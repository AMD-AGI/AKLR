# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""scripts/lint/check_plugin_layout.py: what it takes and what it refuses of the directories under
aklr/plugins, on trees made up for the test. No file of the repository's plugins is read.
"""

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

from aklr.core.platform.device import Machine

ROOT = Path(__file__).parents[2]


def load(path: str):
    """A script of the repository's, as a module."""
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # a dataclass looks its module up
    spec.loader.exec_module(module)
    return module


layout = load("scripts/lint/check_plugin_layout.py")

P = "aklr/plugins"
K, L, M = f"{P}/sglang/kernels", f"{P}/sglang/layers", f"{P}/sglang/models"
MONO = f"{P}/sglang/monokernels"
C = f"{P}/vllm/custom_ops"
SPARSE = f"{K}/attention/dsa/sparse"  # sglang/kernels/ops/attention/dsa/sparse.py
INDEXER = f"{L}/attention/qsa/indexer"  # sglang/srt/layers/attention/qsa/indexer.py
MACHINES = {"MI300X": "gfx942", "MI355X": "gfx950"}


def declared(decorator: str, *targets: str) -> str:
    """The text of a file declaring a class with the decorator, once for each target."""
    lines = [f'@{decorator}(target="{target}", version="==1")' for target in targets]
    return "\n".join([*lines, "class Ours:", "    pass", ""])


# every module, with what the rules let it hold
GOOD = {
    f"{P}/README.md": "",
    f"{P}/declare.py": "",
    f"{P}/sglang/__init__.py": "",
    # laid out by sglang's files: an operator's directory at some depth, packages on the way
    f"{K}/__init__.py": "",
    f"{K}/attention/__init__.py": "",
    f"{K}/attention/dsa/__init__.py": "",
    f"{SPARSE}/__init__.py": "",
    f"{SPARSE}/operator.py": declared("sgl_kernel", "sglang.kernels.ops.attention.dsa.sparse.fwd"),
    f"{SPARSE}/reference.py": "",
    f"{SPARSE}/shared.py": "",
    f"{SPARSE}/impls/gfx950/00000001.json": "",
    f"{SPARSE}/results/gfx950/MI355X/00000001.results.json": "",
    f"{SPARSE}/traces/steps.jsonl": "",
    f"{SPARSE}/workloads/glm53.json": "",
    # laid out by sglang's files too, the declarations in layer.py
    f"{L}/__init__.py": "",
    f"{L}/attention/__init__.py": "",
    f"{L}/attention/qsa/__init__.py": "",
    f"{INDEXER}/__init__.py": "",
    f"{INDEXER}/layer.py": declared("sgl_layer", "sglang.srt.layers.attention.qsa.indexer.Indexer"),
    f"{INDEXER}/operator.py": "",
    f"{L}/activation/__init__.py": "",
    f"{L}/activation/layer.py": declared("sgl_layer", "sglang.srt.layers.activation.SiluAndMul"),
    f"{L}/activation/operator.py": "",
    f"{L}/activation/impls/gfx942/00000002.json": "",
    f"{L}/activation/results/gfx942/MI300X/00000002.results.json": "",
    # a unit that is a model's directory: laid out as the model has it, operators' directories inside
    f"{M}/glm53/__init__.py": "",
    f"{M}/glm53/model.py": '@sgl_model(architecture="Glm", version="==1")\nclass Ours:\n    pass\n',
    f"{M}/glm53/docs/notes.md": "",
    f"{M}/glm53/layers/__init__.py": "",
    f"{M}/glm53/layers/moe/__init__.py": "",
    f"{M}/glm53/layers/moe/operator.py": "",
    f"{M}/glm53/layers/moe/impls/gfx950/00000003.json": "",
    # a model of its own files and its blocks alone, declared by a call in its __init__.py; choose.py is the
    # module's own, so the framework's
    f"{MONO}/choose.py": "",
    f"{MONO}/glm53/__init__.py": 'sgl_monokernel(architecture="Glm", version="==1")\n',
    f"{MONO}/glm53/spec.py": "",
    f"{MONO}/glm53/draft.py": "",
    f"{MONO}/glm53/check.py": "",
    f"{MONO}/glm53/embed/__init__.py": "",
    f"{MONO}/glm53/embed/operator.py": "",
    f"{MONO}/glm53/embed/impls/gfx950/00000006.json": "",
    # an engine that is a module, laid out by aiter's source files
    f"{P}/aiter/provider.py": "",
    f"{P}/aiter/ops/__init__.py": "",
    f"{P}/aiter/ops/gemm_op_a8w8/__init__.py": "",
    f"{P}/aiter/ops/gemm_op_a8w8/operator.py": (
        '@aiter_op(target="gemm_a8w8_blockscale", op_version=1, version="==1", '
        'path="aiter/ops/gemm_op_a8w8.py")\n'
        "class Ours:\n"
        "    pass\n"
    ),
    # a unit that is an operator's directory; a declaration under an if on the engine's version
    f"{P}/vllm/custom_ops/activation/__init__.py": "",
    f"{P}/vllm/custom_ops/activation/operator.py": "",
    f"{P}/vllm/custom_ops/activation/custom_op.py": "if new:\n"
    + "".join(f"    {line}\n" for line in declared("vllm_custom_op", "vllm.layers.SiluAndMul").splitlines()),
}


def wrong(added: dict[str, str] | None = None, removed: tuple[str, ...] = ()) -> list[str]:
    """What the check finds wrong with GOOD changed so."""
    files = {file: text for file, text in (GOOD | (added or {})).items() if file not in removed}
    return layout.problems(sorted(files), files.__getitem__, MACHINES)


def test_a_tree_laid_out_by_the_rules_has_nothing_wrong():
    assert wrong() == []


@pytest.mark.parametrize(
    ("file", "told"),
    [
        (f"{P}/tgi/__init__.py", f"{P}/tgi/: not an engine's directory"),
        (f"{P}/sglang/lora/rank/operator.py", f"{P}/sglang/lora/: not a module"),
    ],
)
def test_a_directory_of_no_engine_or_no_module_is_refused(file, told):
    (line,) = wrong({file: ""})
    assert line.startswith(told)


@pytest.mark.parametrize(
    ("added", "told"),
    [
        # shared code, in no unit
        (
            {f"{C}/common/__init__.py": "", f"{C}/common/helper.py": ""},
            [f"{C}/common/: a directory", f"{C}/common/: "],
        ),
        (
            {f"{C}/activation/custom_op.py": "class Ours:\n    pass\n"},
            [f"{C}/activation/: a directory here has a custom_op.py"],
        ),
        (
            {f"{C}/activation/custom_op.py": "def broken(:\n"},
            [f"{C}/activation/: a directory here has a custom_op.py"],
        ),
        (
            {f"{M}/qwen/__init__.py": "", f"{M}/qwen/blocks.py": ""},
            [f"{M}/qwen/: a directory here has a model.py"],
        ),
        ({f"{MONO}/qwen/__init__.py": ""}, [f"{MONO}/qwen/: a directory here has a __init__.py"]),
    ],
)
def test_by_default_a_directory_under_a_module_is_a_unit_that_declares(added, told):
    found = wrong(added)
    assert len(found) == len(told) and all(
        line.startswith(start) for line, start in zip(found, told, strict=True)
    )


def test_a_unit_that_is_an_operators_directory_has_an_operator():
    (line,) = wrong(removed=(f"{C}/activation/operator.py",))
    assert line.startswith(f"{C}/activation/: a directory here is an operator's")


@pytest.mark.parametrize(
    ("added", "told"),
    [
        ({f"{MONO}/glm53/weights.py": ""}, f"{MONO}/glm53/weights.py: a model's directory holds __init__.py"),
        # kernels in no block, so with no evaluation
        (
            {f"{MONO}/glm53/gfx950/moe.py": "", f"{MONO}/glm53/gfx950/stages/gemv.py": ""},
            f"{MONO}/glm53/gfx950/: a directory of a model is a block's",
        ),
        # a block at a deeper level
        (
            {f"{MONO}/glm53/layers/__init__.py": "", f"{MONO}/glm53/layers/moe/__init__.py": ""}
            | {f"{MONO}/glm53/layers/moe/operator.py": ""},
            f"{MONO}/glm53/layers/: a directory of a model is a block's",
        ),
    ],
)
def test_a_mono_kernels_model_holds_its_own_files_and_its_blocks_alone(added, told):
    (line,) = wrong(added)
    assert line.startswith(told)


OPS, LAYERS = "sglang.kernels.ops.", "sglang.srt.layers."


@pytest.mark.parametrize(
    "added",
    [
        # a package's __init__.py: its operators in the package's directory, another file's under it
        {
            f"{K}/gemm/__init__.py": "",
            f"{K}/gemm/operator.py": declared("sgl_kernel", OPS + "gemm.fp8_scaled_mm"),
            f"{K}/gemm/mxfp8/__init__.py": "",
            f"{K}/gemm/mxfp8/operator.py": declared("sgl_kernel", OPS + "gemm.mxfp8.linear"),
        },
        # a function at two paths in two versions of sglang: the directory is one of them
        {
            f"{SPARSE}/operator.py": declared(
                "sgl_kernel", OPS + "attention.old.sparse.fwd", OPS + "attention.dsa.sparse.fwd"
            )
        },
        # a file's classes share its directory, a subclass each
        {
            f"{L}/activation/layer.py": declared("sgl_layer", LAYERS + "activation.SiluAndMul")
            + declared("sgl_layer", LAYERS + "activation.GeluAndMul").replace("Ours", "Other")
        },
        # a file of sglang's named layer.py: a directory layer/, its own layer.py inside
        {
            f"{L}/moe/__init__.py": "",
            f"{L}/moe/layer/__init__.py": "",
            f"{L}/moe/layer/layer.py": declared("sgl_layer", LAYERS + "moe.layer.FusedMoE"),
            f"{L}/moe/layer/operator.py": "",
        },
        # aiter: top-level file and nested file matching @aiter_op(..., path=...)
        {
            f"{P}/aiter/mla/__init__.py": "",
            f"{P}/aiter/mla/operator.py": (
                '@aiter_op(target="mla_decode_fwd", op_version=1, version="==1", path="aiter/mla.py")\n'
                "class Ours:\n"
                "    pass\n"
            ),
        },
    ],
)
def test_a_module_laid_out_by_the_engines_files_takes(added):
    assert wrong(added) == []


@pytest.mark.parametrize(
    ("added", "told"),
    [
        # a name of its author's
        (
            {
                f"{K}/sparse_mla/__init__.py": "",
                f"{K}/sparse_mla/operator.py": declared("sgl_kernel", OPS + "attention.dsa.sparse.fwd"),
            },
            f"{K}/sparse_mla/operator.py: Ours serves {OPS}attention.dsa.sparse.fwd, so it is defined in"
            f" {SPARSE}/",
        ),
        # aiter: directory does not match path
        (
            {
                f"{P}/aiter/gemm/__init__.py": "",
                f"{P}/aiter/gemm/operator.py": (
                    '@aiter_op(target="gemm_a8w8", op_version=1, version="==1", '
                    'path="aiter/ops/gemm_op_a8w8.py")\n'
                    "class Ours:\n"
                    "    pass\n"
                ),
            },
            f"{P}/aiter/gemm/operator.py: Ours serves aiter/ops/gemm_op_a8w8.py, so it is defined in"
            f" {P}/aiter/ops/gemm_op_a8w8/",
        ),
        # aiter: path is not a string literal (or missing)
        (
            {
                f"{P}/aiter/ops/gemm_op_a8w8/operator.py": (
                    '@aiter_op(target="gemm_a8w8", op_version=1, version="==1", path=PATH)\n'
                    "class Ours:\n"
                    "    pass\n"
                ),
            },
            f"{P}/aiter/ops/gemm_op_a8w8/operator.py: Ours: write each path out",
        ),
        # aiter: path not under aiter/*.py
        (
            {
                f"{P}/aiter/ops/gemm_op_a8w8/operator.py": (
                    '@aiter_op(target="gemm_a8w8", op_version=1, version="==1", path="ops/gemm_op_a8w8.py")\n'
                    "class Ours:\n"
                    "    pass\n"
                ),
            },
            f"{P}/aiter/ops/gemm_op_a8w8/operator.py: Ours serves ops/gemm_op_a8w8.py,"
            " so it is defined in no",
        ),
        ({f"{P}/aiter/ops/util.py": ""}, f"{P}/aiter/ops/util.py: in no operator's directory"),
        ({f"{K}/common/__init__.py": ""}, f"{K}/common/__init__.py: in no operator's directory"),
        (
            {f"{K}/attention/dsv4/__init__.py": ""},
            f"{K}/attention/dsv4/__init__.py: in no operator's directory",
        ),
        ({f"{K}/attention/dsa/util.py": ""}, f"{K}/attention/dsa/util.py: in no operator's directory"),
        ({f"{SPARSE}/helpers/util.py": ""}, f"{SPARSE}/helpers/util.py: in no operator's directory"),
        (
            {f"{K}/attention/traces/steps.jsonl": ""},
            f"{K}/attention/traces/steps.jsonl: in no operator's directory",
        ),
        ({f"{SPARSE}/operator.py": "class Ours:\n    pass\n"}, f"{SPARSE}/operator.py: declares nothing"),
        (
            {f"{SPARSE}/operator.py": "@sgl_kernel(target=TARGET, version='==1')\nclass Ours:\n    pass\n"},
            f"{SPARSE}/operator.py: Ours: write each target out",
        ),
        (
            {f"{SPARSE}/operator.py": declared("sgl_kernel", "sglang.srt.layers.sparse.fwd")},
            f"{SPARSE}/operator.py: Ours serves sglang.srt.layers.sparse.fwd, so it is defined in no",
        ),
        ({f"{SPARSE}/operator.py": "def broken(:\n"}, f"{SPARSE}/operator.py:1: not Python"),
        # the same of a module that declares in another file than operator.py
        (
            {
                f"{L}/indexer/__init__.py": "",
                f"{L}/indexer/layer.py": declared("sgl_layer", LAYERS + "attention.qsa.indexer.Indexer"),
                f"{L}/indexer/operator.py": "",
            },
            f"{L}/indexer/layer.py: Ours serves {LAYERS}attention.qsa.indexer.Indexer, so it is defined in"
            f" {INDEXER}/",
        ),
        ({f"{L}/attention/qsa/util.py": ""}, f"{L}/attention/qsa/util.py: in no operator's directory"),
        ({f"{INDEXER}/helpers/util.py": ""}, f"{INDEXER}/helpers/util.py: in no operator's directory"),
        ({f"{INDEXER}/layer.py": "class Ours:\n    pass\n"}, f"{INDEXER}/layer.py: declares nothing"),
    ],
)
def test_a_module_laid_out_by_the_engines_files_refuses(added, told):
    (line,) = wrong(added)
    assert line.startswith(told)


def test_an_operators_directory_has_the_file_its_module_declares_in():
    (line,) = wrong(removed=(f"{INDEXER}/layer.py",))
    assert line.startswith(f"{INDEXER}/: has no layer.py, which declares with sgl_layer")


def test_a_directory_that_declares_and_has_no_operator_is_no_operators_directory():
    found = wrong(removed=(f"{INDEXER}/operator.py",))
    assert [line.partition(": ")[0] for line in found] == [
        f"{L}/attention/__init__.py",
        f"{L}/attention/qsa/__init__.py",
        f"{INDEXER}/__init__.py",
        f"{INDEXER}/layer.py",
    ]
    assert all("in no operator's directory" in line for line in found)


MOE = f"{M}/glm53/layers/moe"


@pytest.mark.parametrize(
    ("added", "removed", "told"),
    [
        (
            {f"{L}/activation/NOTES.md": ""},
            (),
            f"{L}/activation/NOTES.md: an operator's directory holds .py files alone",
        ),
        (
            {f"{C}/activation/helpers/util.py": ""},
            (),
            f"{C}/activation/helpers/util.py: an operator's directory has impls",
        ),
        (
            {f"{MOE}/inner/__init__.py": "", f"{MOE}/inner/operator.py": ""},
            (),
            f"{MOE}/inner/: an operator's directory is not inside another's",
        ),
        (
            {f"{MOE}/traces/run1/steps.jsonl": ""},
            (),
            f"{MOE}/traces/run1/steps.jsonl: traces/ holds .json and .jsonl files",
        ),
        (
            {f"{MOE}/workloads/record.py": ""},
            (),
            f"{MOE}/workloads/record.py: workloads/ holds .json and .jsonl files",
        ),
        ({}, (f"{MOE}/__init__.py",), f"{MOE}/: has no __init__.py"),
        ({}, (f"{M}/glm53/layers/__init__.py",), f"{M}/glm53/layers/: has no __init__.py"),
        ({}, (f"{K}/attention/dsa/__init__.py",), f"{K}/attention/dsa/: has no __init__.py"),
    ],
)
def test_an_operators_directory_that_holds_what_it_may_not_is_refused(added, removed, told):
    (line,) = wrong(added, removed)
    assert line.startswith(told)


@pytest.mark.parametrize(
    ("file", "told"),
    [
        (f"{SPARSE}/impls/00000004.json", "a kernel is impls/<arch>/<id>.json"),  # under no arch
        (f"{SPARSE}/impls/gfx90a/00000004.json", "a kernel is impls/<arch>/<id>.json"),  # an arch not known
        (f"{SPARSE}/impls/gfx950/fast_one.json", "a kernel is impls/<arch>/<id>.json"),  # no id
        (f"{SPARSE}/impls/gfx950/v2/00000004.json", "a kernel is impls/<arch>/<id>.json"),
        (f"{SPARSE}/impls/gfx950/notes.md", "a kernel is impls/<arch>/<id>.json"),
        (f"{SPARSE}/results/gfx950/00000001.results.json", "results are results/<arch>/<machine>/"),
        (f"{SPARSE}/results/gfx950/MI300X/00000001.results.json", "results are results/<arch>/<machine>/"),
        (f"{SPARSE}/results/gfx950/MI300X_VF/00000001.results.json", "results are results/<arch>/<machine>/"),
        (f"{SPARSE}/results/gfx950/MI355X/00000001.report.txt", "results are results/<arch>/<machine>/"),
        (f"{SPARSE}/results/gfx950/MI355X/00000009.results.json", "results of no kernel"),
        (f"{M}/glm53/impls/gfx950/00000005.json", "impls/ is of an operator's directory"),
    ],
)
def test_a_kernel_or_results_file_elsewhere_than_the_rule_has_it_is_refused(file, told):
    (line,) = wrong({file: ""})
    assert line.startswith(f"{file}: {told}")


def test_an_id_is_one_kernels_in_the_whole_repository():
    again = f"{L}/activation/impls/gfx942/00000001.json"  # the id of a kernel of sglang/kernels
    found = wrong({again: ""})
    assert [line.partition(": ")[0] for line in found] == [f"{SPARSE}/impls/gfx950/00000001.json", again]
    assert all("another kernel has this id" in line for line in found)


def test_the_machines_are_read_off_the_file_that_lists_them():
    source = (ROOT / layout.DEVICES).read_text()
    assert layout.known_machines(source) == {machine.value: machine.arch.value for machine in Machine}
    with pytest.raises(ValueError, match="are not as this check reads them"):
        layout.known_machines("class Machine:\n    MI355X = 'MI355X'\n")


def test_the_modules_are_those_the_change_check_lets_a_pull_request_change():
    allowed = load(".github/scripts/check_changes.py").ALLOWED
    assert {pattern.removesuffix("/*/**") for pattern in allowed if pattern.endswith("/*/**")} == set(
        layout.MODULES
    )


def test_a_declaration_is_found_by_the_name_its_file_imports_the_decorator_as():
    source = (
        'from aklr.plugins.sglang.layers import sgl_layer as serves\n@serves(target="a.B")\nclass Ours: ...'
    )
    ((cls, call),) = layout.declarations(ast.parse(source), "sgl_layer")
    assert cls.name == "Ours"
    assert ast.unparse(call) == "serves(target='a.B')"
