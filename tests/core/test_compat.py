# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import importlib
import importlib.abc
import importlib.util
import json
import logging
import sys
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from aklr.core.compat import (
    PatchError,
    PatchRegistry,
    PatchSkipped,
    installed,
    rewrite_source,
    unmet,
)
from aklr.core.platform import env

COMMIT = "a6c759b1fc700cbe856ebc57770c549ac010ea3b"
VCS = {"url": "https://x/a.git", "vcs_info": {"vcs": "git", "commit_id": COMMIT}}
RUN = "def run():\n    return 1\n"


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., Path]]:
    """``install(name, dist, version, direct_url=None, source=None)``: a package ``name`` installed by the
    distribution ``dist`` at ``version`` in a fresh directory first on ``sys.path``; with ``source``, an
    editable install of the package under that directory. Its module is dropped from ``sys.modules`` and
    ``sys.meta_path`` is restored after the test."""
    root = tmp_path / "site"
    root.mkdir()
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    names: list[str] = []

    def install(
        name: str, dist: str, version: str, direct_url: dict | None = None, source: Path | None = None
    ) -> Path:
        package = (source or root) / name
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("")
        if source is not None:
            monkeypatch.syspath_prepend(str(source))
        info = root / f"{dist.replace('-', '_')}-0.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist}\nVersion: {version}\n")
        if direct_url is not None:
            (info / "direct_url.json").write_text(json.dumps(direct_url))
        monkeypatch.delitem(sys.modules, name, raising=False)
        names.append(name)
        importlib.invalidate_caches()
        return package

    yield install
    for name in names:
        for module in [m for m in sys.modules if m == name or m.startswith(f"{name}.")]:
            del sys.modules[module]


def patched_module(site, source: str):
    package = site("aklr_fake_pkg", "aklr-fake-pkg", "1.0")
    (package / "__init__.py").write_text(source)
    return importlib.import_module("aklr_fake_pkg")


def raising(error: Exception) -> Callable:
    def patch(target):
        raise error

    return patch


@pytest.mark.parametrize(
    ("version", "direct_url", "spec", "met"),
    [
        ("0.5.23+rocm10", None, "0.5.23", True),
        ("0.5.23+rocm10", None, "0.5.23+rocm10", True),
        ("0.5.23+rocm10", None, "!=0.5.23+rocm10", False),
        ("0.5.24", None, "0.5.23", False),
        ("0.5.24.dev20261201", None, ">=0.5.23,<0.5.25", True),
        ("0.5.22", None, ">=0.5.23,<0.5.25", False),
        ("0.5.24", None, ["0.5.23", "0.5.24"], True),
        ("0.1.0", VCS, f"@{COMMIT}", True),
        ("0.1.0", VCS, "@a6c759b", True),
        ("0.1.0.dev3+ga6c759b1.d20261201", None, f"@{COMMIT}", True),
        ("0.1.0.dev3+g285579b6", None, f"@{COMMIT}", False),
        ("0.1.0", None, f"@{COMMIT}", False),
    ],
    ids=[
        "local-label",
        "same-local-label",
        "excluded-local-label",
        "other-release",
        "daily-in-range",
        "below-range",
        "any-of",
        "direct-url",
        "short-spec",
        "scm-version",
        "other-commit",
        "no-commit",
    ],
)
def test_requires_matches_the_installed_package(site, version, direct_url, spec, met):
    site("aklr_fake_pkg", "aklr-fake-pkg", version, direct_url)
    assert (unmet({"aklr_fake_pkg": spec}, "sglang") is None) is met


def test_installed_reads_the_distribution_the_commit_and_the_dirty_mark(site):
    site("aiter", "amd-aiter", "0.1.0.dev3+g285579b6.d20261201")
    package = installed("aiter")
    assert (package.distribution, package.commit, package.dirty) == ("amd-aiter", "285579b6", True)


def test_installed_follows_an_editable_install_to_its_source(site, tmp_path):
    source = tmp_path / "src"
    url = {"url": source.as_uri(), "dir_info": {"editable": True}}
    site("aklr_fake_pkg", "aklr-fake-pkg", "1.0", url, source=source)
    assert installed("aklr_fake_pkg").version == "1.0"


class EditableFinder(importlib.abc.MetaPathFinder):
    """An editable install's finder, as setuptools appends it to ``sys.meta_path``: ``name`` from ``source``."""

    def __init__(self, name: str, source: Path):
        self.name, self.source = name, source

    def find_spec(self, fullname, path, target=None):
        if fullname != self.name:
            return None
        init = self.source / fullname / "__init__.py"
        return importlib.util.spec_from_file_location(
            fullname, init, submodule_search_locations=[str(init.parent)]
        )


def test_a_checkout_root_on_the_path_does_not_hide_an_editable_install(site, tmp_path, monkeypatch):
    # sglang's image: the editable sglang behind its finder, the working directory /sgl-workspace holding sglang/
    source = tmp_path / "src"
    url = {"url": source.as_uri(), "dir_info": {"editable": True}}
    site("aklr_fake_pkg", "aklr-fake-pkg", "1.0", url, source=source)
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != str(source)])
    sys.meta_path.append(EditableFinder("aklr_fake_pkg", source))
    workdir = tmp_path / "workdir"
    (workdir / "aklr_fake_pkg").mkdir(parents=True)
    monkeypatch.syspath_prepend(str(workdir))
    importlib.invalidate_caches()
    assert importlib.util.find_spec("aklr_fake_pkg").origin is None
    assert installed("aklr_fake_pkg").version == "1.0"
    assert unmet({"aklr_fake_pkg": "1.0"}, "sglang") is None


def test_a_module_its_distribution_did_not_install_is_not_installed(site, tmp_path, monkeypatch):
    site("aklr_fake_pkg", "aklr-fake-pkg", "1.0")
    shadow = tmp_path / "shadow"
    (shadow / "aklr_fake_pkg").mkdir(parents=True)
    (shadow / "aklr_fake_pkg" / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(shadow))
    assert installed("aklr_fake_pkg") is None
    assert unmet({"aklr_fake_pkg": "1.0"}, "sglang") == "aklr_fake_pkg is not installed"


@pytest.mark.parametrize(
    ("records", "owner"),
    [({"aiter": "aiter/__init__.py,,\n", "amd-aiter": "aiter_old/__init__.py,,\n"}, "aiter"), ({}, None)],
    ids=["record-names-it", "ambiguous"],
)
def test_installed_takes_the_one_distribution_that_installed_the_module(site, records, owner):
    root = site("aiter", "aiter", "0.1.0").parent
    stale = root / "amd_aiter-0.dist-info"
    stale.mkdir()
    (stale / "METADATA").write_text("Metadata-Version: 2.1\nName: amd-aiter\nVersion: 0.0.1\n")
    for dist, record in records.items():
        (root / f"{dist.replace('-', '_')}-0.dist-info" / "RECORD").write_text(record)
    package = installed("aiter")
    assert (package and package.distribution) == owner


def test_requires_holds_if_one_mapping_does_and_a_framework_only_in_its_process(site):
    site("sglang", "sglang", "0.5.23")
    requires = [{"vllm": "0.34.0"}, {"sglang": "0.5.22"}]
    assert unmet(requires, "sglang") == "for vllm, not sglang; sglang 0.5.23 is not 0.5.22"
    assert unmet([*requires, {"sglang": "0.5.23"}], "sglang") is None


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"requires": {"aklr_fake_pkg": "@abc"}, "module": "m"}, "requires"),
        ({"requires": {"aklr_fake_pkg": "not a version"}, "module": "m"}, "requires"),
        ({"requires": {"aklr_fake_pkg": []}, "module": "m"}, "requires"),
        ({"requires": [], "module": "m"}, "requires"),
        ({"requires": {}, "module": "m", "replace": "m.f"}, "exactly one of module= and replace="),
    ],
    ids=["short-commit", "bad-version", "no-spec", "no-mapping", "two-targets"],
)
def test_a_malformed_patch_fails_at_registration(kwargs, match):
    with pytest.raises(ValueError, match=match):
        PatchRegistry().register("p", **kwargs)


@pytest.mark.parametrize("imported_before", [False, True], ids=["later", "already"])
def test_a_module_patch_runs_once_when_its_module_is_imported(site, imported_before):
    site("aklr_fake_pkg", "aklr-fake-pkg", "1.0")
    if imported_before:
        importlib.import_module("aklr_fake_pkg")
    registry, seen = PatchRegistry(), []
    registry.register("p", requires={}, module="aklr_fake_pkg")(lambda module: seen.append(module.__name__))
    registry.apply("sglang")
    registry.apply("sglang")
    assert seen == (["aklr_fake_pkg"] if imported_before else [])
    importlib.import_module("aklr_fake_pkg")
    assert seen == ["aklr_fake_pkg"]


def test_replace_patches_compose_by_priority_then_registration(site):
    module = patched_module(site, "class Runner:\n    def run(self):\n        return 'sglang'\n")
    registry = PatchRegistry()
    for patch_id, priority in [("late", 60), ("first", 10), ("second", 50), ("third", 50)]:

        def wrap(original, suffix=f"+{patch_id}"):
            return lambda self: original(self) + suffix

        registry.register(patch_id, requires={}, replace="aklr_fake_pkg.Runner.run", priority=priority)(wrap)
    registry.apply("sglang")
    assert module.Runner().run() == "sglang+first+second+third+late"


def test_patches_run_by_priority_across_their_targets(site):
    patched_module(site, "def f():\n    pass\n\n\ndef g():\n    pass\n")
    registry, order = PatchRegistry(), []
    for patch_id, target, priority in [("f30", "f", 30), ("g20", "g", 20), ("f10", "f", 10)]:

        def record(original, patch_id=patch_id):
            order.append(patch_id)
            return original

        registry.register(patch_id, requires={}, replace=f"aklr_fake_pkg.{target}", priority=priority)(record)
    registry.apply("sglang")
    assert order == ["f10", "g20", "f30"]


def test_a_module_patch_runs_when_a_replace_patch_imports_its_module(site):
    package = site("aklr_fake_pkg", "aklr-fake-pkg", "1.0")
    (package / "sub.py").write_text(RUN)
    registry, seen = PatchRegistry(), []
    registry.register("module", requires={}, module="aklr_fake_pkg.sub", priority=10)(
        lambda module: seen.append(module.__name__)
    )
    registry.register("replace", requires={}, replace="aklr_fake_pkg.sub.run")(lambda run: run)
    registry.apply("sglang")
    assert seen == ["aklr_fake_pkg.sub"]


def test_a_target_whose_import_fails_is_logged_and_skipped(site, caplog):
    package = site("aklr_fake_pkg", "aklr-fake-pkg", "1.0")
    (package / "broken.py").write_text("raise RuntimeError('no device')\n")
    registry = PatchRegistry()
    registry.register("p", requires={}, replace="aklr_fake_pkg.broken.run")(lambda run: run)
    registry.apply("sglang")
    assert "aklr_fake_pkg.broken.run is not there; not applied: p" in caplog.text


def test_a_strict_module_patch_that_failed_runs_again_when_the_import_is_retried(site, monkeypatch):
    site("aklr_fake_pkg", "aklr-fake-pkg", "1.0")
    monkeypatch.setenv("AKLR_COMPAT_PATCHES_STRICT", "1")
    env.reset_cache()
    registry, calls = PatchRegistry(), []

    def flaky(module):
        calls.append(module.__name__)
        if len(calls) == 1:
            raise PatchError("not yet")

    registry.register("p", requires={}, module="aklr_fake_pkg")(flaky)
    registry.apply("sglang")
    with pytest.raises(PatchError, match="not yet"):
        importlib.import_module("aklr_fake_pkg")
    importlib.import_module("aklr_fake_pkg")
    assert calls == ["aklr_fake_pkg", "aklr_fake_pkg"]


def test_a_module_patch_leaves_the_siblings_its_loader_imports_alone(tmp_path, monkeypatch):
    archive = tmp_path / "packages.zip"
    with zipfile.ZipFile(archive, "w") as packages:
        packages.writestr("aklr_fake_zip/__init__.py", "")
        packages.writestr("aklr_fake_zip/a.py", "A = 1\n")
        packages.writestr("aklr_fake_zip/b.py", "B = 2\n")
    monkeypatch.syspath_prepend(str(archive))
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    registry, seen = PatchRegistry(), []
    registry.register("p", requires={}, module="aklr_fake_zip.a")(lambda module: seen.append(module.A))
    registry.apply("sglang")
    try:
        importlib.import_module("aklr_fake_zip.a")
        assert importlib.import_module("aklr_fake_zip.b").B == 2
    finally:
        for name in [m for m in sys.modules if m.split(".")[0] == "aklr_fake_zip"]:
            del sys.modules[name]
    assert seen == [1]


def test_skipped_patches_leave_the_function_and_log_why(site, caplog):
    module = patched_module(site, RUN)
    registry, original = PatchRegistry(), module.run
    registry.register("old", requires={"aklr_fake_pkg": "2.0"}, replace="aklr_fake_pkg.run")(lambda run: None)
    registry.register("fixed", requires={}, replace="aklr_fake_pkg.run")(
        raising(PatchSkipped("already fixed"))
    )
    with caplog.at_level(logging.INFO, logger="aklr.core.compat"):
        registry.apply("sglang")
    assert module.run is original
    assert "skipped old: aklr_fake_pkg 1.0 is not 2.0" in caplog.text
    assert "skipped fixed: already fixed" in caplog.text


def test_a_failing_patch_is_logged_and_the_others_still_apply(site, caplog):
    module = patched_module(site, RUN)
    registry = PatchRegistry()
    registry.register("broken", requires={}, replace="aklr_fake_pkg.run", priority=10)(
        raising(PatchError("anchor moved"))
    )
    registry.register("works", requires={}, replace="aklr_fake_pkg.run")(lambda run: lambda: run() + 1)
    registry.apply("sglang")
    assert module.run() == 2
    assert "broken failed on aklr_fake_pkg.run and is not applied" in caplog.text


@pytest.mark.parametrize(
    ("source", "match"),
    [(RUN, "anchor moved"), ("", "aklr_fake_pkg.run is not there for p")],
    ids=["fails", "absent"],
)
def test_strict_raises_what_would_be_logged(site, monkeypatch, source, match):
    patched_module(site, source)
    monkeypatch.setenv("AKLR_COMPAT_PATCHES_STRICT", "1")
    env.reset_cache()
    registry = PatchRegistry()
    registry.register("p", requires={}, replace="aklr_fake_pkg.run")(raising(PatchError("anchor moved")))
    with pytest.raises(PatchError, match=match):
        registry.apply("sglang")


def test_a_strict_failure_leaves_the_framework_to_apply_again(site, monkeypatch):
    package = site("aklr_fake_pkg", "aklr-fake-pkg", "1.0")
    (package / "__init__.py").write_text(RUN)
    (package / "sub.py").write_text("")
    monkeypatch.setenv("AKLR_COMPAT_PATCHES_STRICT", "1")
    env.reset_cache()
    registry, calls = PatchRegistry(), []

    def flaky(run):
        calls.append("replace")
        if len(calls) == 1:
            raise PatchError("not yet")
        return run

    registry.register("replace", requires={}, replace="aklr_fake_pkg.run")(flaky)
    registry.register("module", requires={}, module="aklr_fake_pkg.sub")(
        lambda module: calls.append("module")
    )
    triggers = len(sys.meta_path)
    with pytest.raises(PatchError, match="not yet"):
        registry.apply("sglang")
    assert len(sys.meta_path) == triggers
    registry.apply("sglang")
    registry.apply("sglang")
    importlib.import_module("aklr_fake_pkg.sub")
    assert calls == ["replace", "replace", "module"]


def test_a_module_patch_a_replace_patch_ran_by_importing_runs_once(site):
    package = site("aklr_fake_pkg", "aklr-fake-pkg", "1.0")
    (package / "sub.py").write_text(RUN)
    registry, seen = PatchRegistry(), []
    registry.register("replace", requires={}, replace="aklr_fake_pkg.sub.run", priority=10)(lambda run: run)
    registry.register("module", requires={}, module="aklr_fake_pkg.sub")(
        lambda module: seen.append(module.__name__)
    )
    registry.apply("sglang")
    assert seen == ["aklr_fake_pkg.sub"]


def test_two_registries_waiting_for_one_module_both_patch_it(site):
    site("aklr_fake_pkg", "aklr-fake-pkg", "1.0")
    seen = []
    for framework in ("sglang", "vllm"):
        registry = PatchRegistry()
        registry.register(framework, requires={}, module="aklr_fake_pkg")(
            lambda module, framework=framework: seen.append(framework)
        )
        registry.apply(framework)
    importlib.import_module("aklr_fake_pkg")
    assert sorted(seen) == ["sglang", "vllm"]


def test_due_lists_the_selected_patches_the_packages_meet(site):
    site("aklr_fake_pkg", "aklr-fake-pkg", "1.0")
    registry = PatchRegistry()
    registry.register("met", requires={"aklr_fake_pkg": "1.0"}, module="m", priority=60)(lambda module: None)
    registry.register("first", requires={}, module="m", priority=10)(lambda module: None)
    registry.register("unmet", requires={"aklr_fake_pkg": "2.0"}, module="m")(lambda module: None)
    registry.register("other", requires={"vllm": "0.34.0"}, module="m")(lambda module: None)
    assert [patch.id for patch in registry.due("sglang")] == ["first", "met"]


@pytest.mark.parametrize(("selection", "applied"), [("none", []), ("b", ["b"]), ("a, b", ["a", "b"])])
def test_aklr_compat_patches_selects_the_patches(site, monkeypatch, selection, applied):
    site("aklr_fake_pkg", "aklr-fake-pkg", "1.0")
    importlib.import_module("aklr_fake_pkg")
    monkeypatch.setenv("AKLR_COMPAT_PATCHES", selection)
    env.reset_cache()
    registry, seen = PatchRegistry(), []
    for patch_id in ("a", "b"):
        registry.register(patch_id, requires={}, module="aklr_fake_pkg")(
            lambda module, patch_id=patch_id: seen.append(patch_id)
        )
    registry.apply("sglang")
    assert seen == applied


def test_aklr_compat_patches_naming_no_patch_fails(monkeypatch):
    monkeypatch.setenv("AKLR_COMPAT_PATCHES", "a,typo")
    env.reset_cache()
    registry = PatchRegistry()
    registry.register("a", requires={}, module="m")(lambda module: None)
    with pytest.raises(ValueError, match="no patch typo"):
        registry.apply("sglang")


def test_a_patch_registered_again_replaces_the_earlier_one(caplog):
    registry = PatchRegistry()
    registry.register("p", requires={}, module="m")(lambda module: "first")
    registry.register("p", requires={}, module="m")(lambda module: "second")
    assert [patch.fn(None) for patch in registry.patches()] == ["second"]
    assert "patch p registered again" in caplog.text


SOURCE = """\
SCALE = 10


class Runner:
    def run(self, x):
        y = x + 1
        return y * SCALE

    def scaled(self, x):
        return x * self.__scale

    __scale = 3
"""


def test_rewrite_source_edits_a_method_in_its_module_keeping_its_lines(site):
    module = patched_module(site, SOURCE)
    run = rewrite_source(module.Runner.run, "y = x + 1\n", "y = x + 2\n")
    assert run(module.Runner(), 1) == 30
    assert run.__qualname__ == "Runner.run"
    run = rewrite_source(module.Runner.run, "return y * SCALE", "return y * MISSING")
    with pytest.raises(NameError) as raised:
        run(module.Runner(), 1)
    assert raised.traceback[-1].lineno + 1 == 7


def test_rewrite_source_shortens_an_anchor(site):
    module = patched_module(site, SOURCE)
    run = rewrite_source(module.Runner.run, "return y * SCALE", "return y")
    assert run(module.Runner(), 1) == 2


def test_rewrite_source_keeps_a_methods_private_names(site):
    module = patched_module(site, SOURCE)
    scaled = rewrite_source(module.Runner.scaled, "return x * self.__scale", "return x * self.__scale + 1")
    assert scaled(module.Runner(), 2) == 7
    assert scaled.__qualname__ == "Runner.scaled"


def test_rewrite_source_edits_what_an_earlier_rewrite_returned(site):
    module = patched_module(site, SOURCE)
    run = rewrite_source(module.Runner.run, "y = x + 1\n", "y = x + 2\n")
    run = rewrite_source(run, "return y * SCALE", "return y * SCALE * 2")
    assert run(module.Runner(), 1) == 60
    with pytest.raises(PatchSkipped, match="already holds the edit"):
        rewrite_source(run, "y = x + 1\n", "y = x + 2\n")


@pytest.mark.parametrize(
    ("old", "new", "raised", "match"),
    [
        ("y = x + 3\n", "y = x + 4\n", PatchError, "there 0 times, not once"),
        ("y", "z", PatchError, "there 2 times, not once"),
        ("y = x + 0\n", "y = x + 1\n", PatchSkipped, "already holds the edit"),
    ],
    ids=["absent", "ambiguous", "applied"],
)
def test_rewrite_source_refuses_code_it_does_not_know(site, old, new, raised, match):
    module = patched_module(site, SOURCE)
    with pytest.raises(raised, match=match):
        rewrite_source(module.Runner.run, old, new)


def test_rewrite_source_refuses_a_closure():
    base = 3

    def uses_base():
        return base

    with pytest.raises(PatchError, match="closes over base"):
        rewrite_source(uses_base, "return base", "return base + 1")
