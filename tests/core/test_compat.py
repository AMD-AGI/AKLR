# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import importlib
import json
import logging
import sys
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


def test_a_module_its_distribution_did_not_install_is_not_installed(site, tmp_path, monkeypatch):
    site("aklr_fake_pkg", "aklr-fake-pkg", "1.0")
    shadow = tmp_path / "shadow"
    (shadow / "aklr_fake_pkg").mkdir(parents=True)
    (shadow / "aklr_fake_pkg" / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(shadow))
    assert installed("aklr_fake_pkg") is None
    assert unmet({"aklr_fake_pkg": "1.0"}, "sglang") == "aklr_fake_pkg is not installed"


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
