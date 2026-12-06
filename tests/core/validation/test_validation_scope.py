# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Which changed paths are schema data, which re-bench every schema, and which schemas
lie under a directory or name a library in kernel.requires."""

import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from aklr.core.validation import ValidationScope

_UUID = "0123456789abcdef"


@pytest.mark.parametrize(
    ("path", "kind"),
    [
        (f"aklr/plugins/aiter/provider/gemm/impls/triton/gemm_n8_k8/{_UUID}.json", "schema_data"),
        (
            f"aklr/plugins/sglang/models/qwen2_moe/impls/triton/qwen2_moe_model_dim8/{_UUID}.json",
            "schema_data",
        ),
        ("aklr/plugins/sglang/models/qwen2_moe/api.py", "other"),
        ("aklr/plugins/aiter/provider/gemm/impls/triton/fp8/fp8_gfx950_m1.json", "other"),
        ("tests/plugins/sglang/test_qwen2_moe_contract.py", "other"),
        ("aklr/core/validation/validators/validation_scope.py", "core"),
        ("stack.json", "core"),
        ("aklr/core/README.md", "other"),
        ("assets/traces/schemas.json", "trace"),
        ("assets/traces/glm52-fp8/a.jsonl.xz", "trace"),
        ("aklr/plugins/sglang/layers/dsa_backend/trace.py", "trace"),
    ],
)
def test_path_kind(path: str, kind: str) -> None:
    assert ValidationScope.path_kind(path) == kind


def test_under_keeps_the_schemas_inside_or_outside_a_directory(tmp_path: Path) -> None:
    aiter, sglang = tmp_path / "aklr/plugins/aiter/a.json", tmp_path / "aklr/plugins/sglang/b.json"
    scope = ValidationScope(tmp_path, "", None, (aiter, sglang), (sglang,))
    assert scope.under("aklr/plugins/aiter") == replace(scope, schema_paths=(aiter,), bench_paths=())
    assert scope.under("aklr/plugins/sglang/").bench_paths == (sglang,)
    assert scope.under("aklr/plugins/ait").schema_paths == ()
    assert scope.under("aklr/plugins/sglang", inside=False) == replace(
        scope, schema_paths=(aiter,), bench_paths=()
    )
    assert scope.under("aklr/plugins/ait", inside=False) == scope
    assert scope.under("./aklr/plugins/aiter") == scope.under("aklr/plugins/aiter")
    assert scope.under(".") == scope
    with pytest.raises(ValueError):
        scope.under("..")


def test_requiring_keeps_the_schemas_whose_kernel_names_a_library(tmp_path: Path) -> None:
    """A CI job of one sglang's image validates the schemas that require sglang; the others are its
    sibling job's. A schema is read as the UTF-8 it is, whatever the locale: its sources' text need not
    be ASCII."""

    def schema(name: str, requires: dict[str, str] | None) -> Path:
        path = tmp_path / f"aklr/plugins/sglang/{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        kernel: dict[str, object] = {"language": "triton", "sources": [{"content": "# 4 × 128 rows"}]}
        if requires is not None:
            kernel["requires"] = requires
        path.write_bytes(json.dumps({"kernel": kernel}, ensure_ascii=False).encode())
        return path

    newer = schema("a", {"triton": ">=3.8", "sglang": ">=0.5.24"})
    older = schema("b", {"triton": ">=3.8"})
    bare = schema("c", None)
    unreadable = tmp_path / "aklr/plugins/sglang/d.json"
    unreadable.write_text("not json")
    scope = ValidationScope(tmp_path, "", None, (newer, older, bare, unreadable), (newer, older))
    assert scope.requiring("sglang") == replace(scope, schema_paths=(newer,), bench_paths=(newer,))
    assert scope.requiring("triton").schema_paths == (newer, older)
    assert scope.requiring("aiter").schema_paths == ()


class _Repo:
    """A git repository of op directories under aklr/plugins, each a contract, its two declarations and
    one kernel schema."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._git("init", "-q")

    def _git(self, *args: str) -> str:
        argv = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(self.root), *args]
        return subprocess.run(argv, check=True, capture_output=True, text=True).stdout.strip()

    def op(self, directory: str, reference: str = "", baseline: str = "") -> Path:
        op_dir = self.root / "aklr/plugins" / directory
        schema = op_dir / f"impls/triton/kernel/{_UUID}.json"
        schema.parent.mkdir(parents=True)
        schema.write_text("{}")
        for name, text in {"contract.py": "", "reference.py": reference, "baseline.py": baseline}.items():
            (op_dir / name).write_text(text)
        return schema

    def commit(self) -> str:
        self._git("add", "-A")
        self._git("commit", "-q", "-m", "c")
        return self._git("rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Repo:
    monkeypatch.chdir(tmp_path)
    return _Repo(tmp_path)


@pytest.mark.parametrize("declaration", ["reference.py", "baseline.py"])
def test_a_changed_declaration_benches_its_ops_schemas(repo: _Repo, declaration: str) -> None:
    gemm, _ = repo.op("aiter/provider/gemm"), repo.op("aiter/provider/topk")
    base = repo.commit()
    (gemm.parents[3] / declaration).write_text("changed = True\n")
    scope = ValidationScope.of_working_tree(base, None)
    assert scope.schema_paths == scope.bench_paths == (gemm,)


def test_a_changed_declaration_benches_the_ops_that_import_it(repo: _Repo) -> None:
    """Through another declaration, however far, or straight from a contract."""
    gemm = repo.op("aiter/provider/gemm")
    moe = repo.op(
        "aiter/provider/moe", reference="from aklr.plugins.aiter.provider.gemm.reference import x\n"
    )
    layer = repo.op("sglang/layers/moe", baseline="import aklr.plugins.aiter.provider.moe.reference\n")
    wired = repo.op("sglang/layers/wired")
    (wired.parents[3] / "contract.py").write_text(
        "from aklr.plugins.aiter.provider.gemm.reference import x\n"
    )
    repo.op("aiter/provider/topk")
    base = repo.commit()
    (gemm.parents[3] / "reference.py").write_text("changed = True\n")
    scope = ValidationScope.of_working_tree(base, None)
    assert set(scope.bench_paths) == {gemm, moe, layer, wired}


def test_a_changed_module_a_declaration_imports_benches_its_ops_schemas(repo: _Repo) -> None:
    """A helper of any name, and the ops whose declarations reach that declaration."""
    gemm = repo.op("aiter/provider/gemm", baseline="from aklr.plugins.aiter.provider.gemm._plan import p\n")
    moe = repo.op("aiter/provider/moe", reference="import aklr.plugins.aiter.provider.gemm.baseline\n")
    repo.op("aiter/provider/topk")
    helper = gemm.parents[3] / "_plan.py"
    helper.write_text("p = 1\n")
    base = repo.commit()
    helper.write_text("p = 2\n")
    scope = ValidationScope.of_working_tree(base, None)
    assert set(scope.bench_paths) == {gemm, moe}


def test_a_changed_file_a_declaration_names_beside_it_benches_its_ops_schemas(repo: _Repo) -> None:
    gemm = repo.op("aiter/provider/gemm", baseline='SOURCE = Path(__file__).with_name("verify.hip")\n')
    repo.op("aiter/provider/topk", baseline='SOURCE = Path(__file__).with_name("verify.hip")\n')
    source = gemm.parents[3] / "verify.hip"
    source.write_text("int a;\n")
    base = repo.commit()
    source.write_text("int b;\n")
    scope = ValidationScope.of_working_tree(base, None)
    assert scope.bench_paths == (gemm,)


def test_a_changed_contract_that_imports_a_declaration_benches_nothing(repo: _Repo) -> None:
    gemm = repo.op("aiter/provider/gemm")
    contract = gemm.parents[3] / "contract.py"
    contract.write_text("from aklr.plugins.aiter.provider.gemm.reference import x\n")
    base = repo.commit()
    contract.write_text("from aklr.plugins.aiter.provider.gemm.reference import x, y\n")
    scope = ValidationScope.of_working_tree(base, None)
    assert scope.bench_paths == ()


def test_an_unchanged_declaration_benches_nothing(repo: _Repo) -> None:
    gemm = repo.op("aiter/provider/gemm")
    base = repo.commit()
    (gemm.parents[3] / "api.py").write_text("changed = True\n")
    scope = ValidationScope.of_working_tree(base, None)
    assert scope.bench_paths == ()
