# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import hashlib
import json
import os
import tarfile

import pytest

from aklr.core.aot.artifacts import ARCHIVE, ArtifactError, load, read_manifest, save, snapshot
from aklr.core.platform.device import DeviceTarget

MI355X = DeviceTarget.from_names("gfx950", "MI355X")
BINDING = {"commit": "c" * 40}


def write(root, files):
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)


def files_under(root):
    return {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}


def caches(root):
    return {name: root / name for name in ("triton", "aklr-kernels", "aiter-jit")}


@pytest.fixture
def built(tmp_path):
    """Native caches as the compilers leave them, beside an empty artifact directory."""
    source = tmp_path / "built"
    group = {"child_paths": {name: str(source / "triton/GOOD" / name) for name in ("k.hsaco", "k.json")}}
    write(
        source,
        {
            "triton/GOOD/k.hsaco": "hsaco",
            "triton/GOOD/k.json": "{}",
            "triton/GOOD/__grp__k.json": json.dumps(group),
            "triton/HALF/__grp__h.json": json.dumps({"child_paths": ["h.hsaco"]}),
            "triton/GOOD/k.lock": "",
            "triton/TMP/tmp.pid_1_2/t.hsaco": "partial",
            "aklr-kernels/hip/pkg/key/lib.so": "library",
            "aklr-kernels/build_locks/pkg": "",
            "aiter-jit/module_gemm.so": "module",
            "aiter-jit/build/module_gemm/gemm.o": "object",
        },
    )
    return source, tmp_path / "artifact"


def test_saved_caches_load_under_other_directories_as_the_compilers_find_them(tmp_path, built):
    source, artifact = built
    saved = save(artifact, caches(source), MI355X, binding=BINDING)
    assert (saved.files, saved.triton_entries_left_out) == (5, 1)
    assert sorted(path.name for path in artifact.iterdir()) == ["aot-cache.tar", "manifest.json"]
    manifest = read_manifest(artifact)
    assert manifest["binding"]["commit"] == "c" * 40
    assert (manifest["binding"]["arch"], manifest["binding"]["hardware"]) == ("gfx950", "MI355X")

    target = tmp_path / "loaded"
    loaded = load(artifact, caches(target), MI355X, binding=BINDING)
    assert (loaded.placed, loaded.present, loaded.triton_groups) == (5, 0, 1)
    assert files_under(target) == {
        "triton/GOOD/k.hsaco",
        "triton/GOOD/k.json",
        "triton/GOOD/__grp__k.json",
        "aklr-kernels/hip/pkg/key/lib.so",
        "aiter-jit/module_gemm.so",
    }
    group = json.loads((target / "triton/GOOD/__grp__k.json").read_text())
    assert group["child_paths"] == {
        name: str(target / "triton/GOOD" / name) for name in ("k.hsaco", "k.json")
    }
    assert not list(target.rglob(".*"))


def test_save_after_a_snapshot_keeps_only_the_files_added_or_changed_since(tmp_path, built):
    source, artifact = built
    before = snapshot(source / "aiter-jit")
    write(source, {"aiter-jit/module_new.so": "new"})
    save(artifact, caches(source), MI355X, since={"aiter-jit": before})
    assert sorted(name for name in read_manifest(artifact)["files"] if name.startswith("aiter-jit/")) == [
        "aiter-jit/module_new.so"
    ]


@pytest.mark.parametrize(
    ("change", "words"),
    [
        ("target", "arch"),
        ("incomplete target", "arch and hardware"),
        ("binding", "commit"),
        ("compiler variable", "TRITON_DEFAULT_FP_FUSION"),
        ("packages", "packages"),
    ],
)
def test_a_load_refuses_an_artifact_saved_for_another_target_or_environment(
    tmp_path, built, monkeypatch, change, words
):
    source, artifact = built
    monkeypatch.delenv("TRITON_DEFAULT_FP_FUSION", raising=False)
    save(artifact, caches(source), MI355X, binding=BINDING)
    target, binding, options = MI355X, BINDING, {}
    if change == "target":
        target = DeviceTarget.from_names("gfx942", "MI300X")
    elif change == "incomplete target":
        target = DeviceTarget.from_names("gfx950", None)
    elif change == "binding":
        binding = {"commit": "d" * 40}
    elif change == "compiler variable":
        monkeypatch.setenv("TRITON_DEFAULT_FP_FUSION", "0")
    elif change == "packages":
        options = {"packages": ("torch",)}
    with pytest.raises(ArtifactError, match=words):
        load(artifact, caches(tmp_path / "loaded"), target, binding=binding, **options)
    assert not (tmp_path / "loaded").exists() or not files_under(tmp_path / "loaded")


def test_compiler_variables_bind_by_digest_without_their_values(tmp_path, built, monkeypatch):
    source, artifact = built
    monkeypatch.setenv("TRITON_REMOTE_TOKEN", "secret-value")
    save(artifact, caches(source), MI355X)
    assert "secret-value" not in (artifact / "manifest.json").read_text()
    monkeypatch.setenv("TRITON_REMOTE_TOKEN", "other-value")
    with pytest.raises(ArtifactError, match="TRITON_REMOTE_TOKEN") as refused:
        load(artifact, caches(tmp_path / "loaded"), MI355X)
    assert "secret-value" not in str(refused.value) and "other-value" not in str(refused.value)


@pytest.mark.parametrize(
    ("given", "words"),
    [
        ({"incomplete target": True}, "arch and hardware"),
        ({"artifact holds a file": True}, "not empty"),
        ({"unknown cache": True}, "xdg"),
    ],
    ids=["incomplete target", "used artifact directory", "unknown cache"],
)
def test_save_refuses_what_it_cannot_load_back(built, given, words):
    source, artifact = built
    target, directories = MI355X, caches(source)
    if "incomplete target" in given:
        target = DeviceTarget.from_names(None, "MI355X")
    if "artifact holds a file" in given:
        write(artifact, {"old": "old"})
    if "unknown cache" in given:
        directories["xdg"] = source / "xdg"
    with pytest.raises(ArtifactError, match=words):
        save(artifact, directories, target)
    assert not (artifact / "manifest.json").exists()


def test_a_load_into_a_used_cache_writes_nothing_unless_the_cache_is_occupied_by_design(tmp_path, built):
    source, artifact = built
    save(artifact, caches(source), MI355X)
    target = tmp_path / "loaded"
    write(target, {"aiter-jit/module_prebuilt.so": "prebuilt"})
    with pytest.raises(ArtifactError, match="fresh cache"):
        load(artifact, caches(target), MI355X)
    assert files_under(target) == {"aiter-jit/module_prebuilt.so"}

    loaded = load(artifact, caches(target), MI355X, occupied={"aiter-jit"})
    assert loaded.placed == 5
    assert "aiter-jit/module_prebuilt.so" in files_under(target)


def test_an_occupied_cache_keeps_its_own_build_of_a_file_and_takes_nothing(tmp_path, built):
    source, artifact = built
    save(artifact, caches(source), MI355X)
    target = tmp_path / "loaded"
    write(target, {"aiter-jit/module_gemm.so": "another build"})
    with pytest.raises(ArtifactError, match="module_gemm.so"):
        load(artifact, caches(target), MI355X, occupied={"aiter-jit"})
    assert files_under(target) == {"aiter-jit/module_gemm.so"}
    assert (target / "aiter-jit/module_gemm.so").read_text() == "another build"


def test_an_incremental_load_places_only_the_missing_files_and_loads_again_as_a_no_op(tmp_path, built):
    source, artifact = built
    save(artifact, caches(source), MI355X)
    target = tmp_path / "loaded"
    first = load(artifact, caches(target), MI355X)
    (target / "triton/GOOD/k.hsaco").unlink()
    write(target, {"triton/OWN/o.hsaco": "compiled here", "aiter-jit/module_prebuilt.so": "prebuilt"})

    refilled = load(artifact, caches(target), MI355X, incremental=True)
    assert (refilled.placed, refilled.present, refilled.triton_groups) == (1, 4, 1)
    again = load(artifact, caches(target), MI355X, incremental=True)
    assert (again.placed, again.present) == (0, 5)
    assert files_under(target) == {
        *(f"triton/GOOD/{name}" for name in ("k.hsaco", "k.json", "__grp__k.json")),
        "triton/OWN/o.hsaco",
        "aklr-kernels/hip/pkg/key/lib.so",
        "aiter-jit/module_gemm.so",
        "aiter-jit/module_prebuilt.so",
    }
    assert first.placed == 5
    assert not list(target.rglob(".*"))


@pytest.mark.parametrize("held", ["other content", "symlink", "directory"])
def test_an_incremental_load_refuses_a_file_held_otherwise_before_writing_anything(tmp_path, built, held):
    source, artifact = built
    save(artifact, caches(source), MI355X)
    target = tmp_path / "loaded"
    conflict = target / "aiter-jit/module_gemm.so"
    conflict.parent.mkdir(parents=True)
    if held == "other content":
        conflict.write_text("another build")
    elif held == "symlink":
        (tmp_path / "elsewhere.so").write_text("module")
        conflict.symlink_to(tmp_path / "elsewhere.so")
    else:
        conflict.mkdir()
    with pytest.raises(ArtifactError, match="module_gemm.so"):
        load(artifact, caches(target), MI355X, incremental=True)
    assert files_under(target) == (set() if held == "directory" else {"aiter-jit/module_gemm.so"})
    assert conflict.is_symlink() == (held == "symlink")
    assert not list(target.rglob(".*"))


def test_an_incremental_load_that_fails_while_placing_unlinks_what_it_placed(tmp_path, built, monkeypatch):
    source, artifact = built
    save(artifact, caches(source), MI355X)
    target = tmp_path / "loaded"
    write(target, {"triton/OWN/o.hsaco": "compiled here"})
    real_link, linked = os.link, []

    def link_twice(source_path, final):
        if len(linked) == 2:
            raise OSError("disk full")
        real_link(source_path, final)
        linked.append(final)

    monkeypatch.setattr(os, "link", link_twice)
    with pytest.raises(ArtifactError, match="disk full"):
        load(artifact, caches(target), MI355X, incremental=True)
    assert len(linked) == 2
    assert files_under(target) == {"triton/OWN/o.hsaco"}
    monkeypatch.setattr(os, "link", real_link)
    assert load(artifact, caches(target), MI355X, incremental=True).placed == 5


def test_the_artifacts_module_names_no_caller_of_its_own():
    from aklr.core.aot import artifacts

    text = open(artifacts.__file__).read().lower()
    assert [word for word in ("bench", "shard", "validation", " ci ") if word in text] == []


def test_tritons_autotune_timings_taken_on_a_cpu_are_never_packed(tmp_path, built):
    source, artifact = built
    write(source, {"triton/AUTOTUNED/fill.autotune.json": '{"configs_timings": []}'})
    save(artifact, caches(source), MI355X)
    assert "triton/AUTOTUNED/fill.autotune.json" not in read_manifest(artifact)["files"]


@pytest.mark.parametrize("link", ["triton", "triton/GOOD", "aiter-jit/dangling"])
def test_a_load_refuses_caches_that_hold_a_symlink(tmp_path, built, link):
    source, artifact = built
    save(artifact, caches(source), MI355X)
    target, outside = tmp_path / "loaded", tmp_path / "outside"
    outside.mkdir()
    (target / link).parent.mkdir(parents=True, exist_ok=True)
    (target / link).symlink_to(outside / "missing" if link.endswith("dangling") else outside)
    with pytest.raises(ArtifactError, match="symlink"):
        load(artifact, caches(target), MI355X)
    assert not list(outside.iterdir())


def test_a_load_without_a_directory_for_a_saved_cache_writes_nothing(tmp_path, built):
    source, artifact = built
    save(artifact, caches(source), MI355X)
    target = tmp_path / "loaded"
    directories = caches(target)
    del directories["aiter-jit"]
    with pytest.raises(ArtifactError, match="aiter-jit"):
        load(artifact, directories, MI355X)
    assert not target.exists() or not files_under(target)


def test_a_failed_load_leaves_the_caches_as_they_were_and_a_retry_loads(tmp_path, built):
    source, artifact = built
    save(artifact, caches(source), MI355X)
    manifest_path = artifact / "manifest.json"
    good = manifest_path.read_text()
    manifest = json.loads(good)
    manifest["files"]["aiter-jit/module_gemm.so"]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))
    target = tmp_path / "loaded"
    with pytest.raises(ArtifactError, match="aiter-jit/module_gemm.so"):
        load(artifact, caches(target), MI355X)
    assert not files_under(target)
    manifest_path.write_text(good)
    assert load(artifact, caches(target), MI355X).placed == 5
    assert os.listdir(target / "aiter-jit") == ["module_gemm.so"]


def test_a_triton_groups_save_keeps_only_complete_groups_and_the_files_they_name(built):
    source, artifact = built
    wrong_entry = {"child_paths": {"e.hsaco": str(source / "triton/GOOD/e.hsaco")}}
    only_itself = {"child_paths": {"__grp__i.json": str(source / "triton/SELF/__grp__i.json")}}
    write(
        source,
        {
            "triton/GOOD/stray.txt": "stray",
            "triton/ORPHAN/o.hsaco": "orphan",
            "triton/ELSE/e.hsaco": "else",
            "triton/ELSE/__grp__e.json": json.dumps(wrong_entry),
            "triton/EMPTY/__grp__n.json": json.dumps({"child_paths": {}}),
            "triton/SELF/__grp__i.json": json.dumps(only_itself),
        },
    )
    saved = save(artifact, {"triton": source / "triton"}, MI355X, binding=BINDING, triton_groups_only=True)
    assert sorted(read_manifest(artifact)["files"]) == [
        "triton/GOOD/__grp__k.json",
        "triton/GOOD/k.hsaco",
        "triton/GOOD/k.json",
    ]
    assert (saved.files, saved.triton_entries_left_out) == (3, 4)

    with pytest.raises(ArtifactError, match="only the triton cache"):
        save(source.parent / "other", caches(source), MI355X, triton_groups_only=True)


def shard(tmp_path, name, groups, children=("s.hsaco", "s.json")):
    """A static shard's triton cache in its own runner directory, saved as triton groups."""
    root = tmp_path / f"runner-{name}" / "triton"
    for entry, content in groups.items():
        group = {"child_paths": {child: str(root / entry / child) for child in children}}
        write(root, {f"{entry}/{child}": content for child in children})
        write(root, {f"{entry}/__grp__s.json": json.dumps(group)})
    root.mkdir(parents=True, exist_ok=True)
    artifact = tmp_path / f"shard-{name}"
    save(artifact, {"triton": root}, MI355X, binding=BINDING | {"shard": name}, triton_groups_only=True)
    return artifact


def test_triton_group_shards_load_with_the_primary_each_native_group_once(tmp_path, built):
    source, artifact = built
    save(artifact, caches(source), MI355X, binding=BINDING)
    shards = {
        shard(tmp_path, "1", {"S": "s", "T": "t"}): BINDING | {"shard": "1"},
        shard(tmp_path, "2", {"S": "s"}, children=("s.json", "s.hsaco")): BINDING | {"shard": "2"},
        shard(tmp_path, "3", {}): BINDING | {"shard": "3"},
    }
    target = tmp_path / "loaded"
    loaded = load(artifact, caches(target), MI355X, binding=BINDING, triton_groups=shards)
    assert (loaded.placed, loaded.present, loaded.triton_groups) == (11, 0, 3)
    assert {name for name in files_under(target) if name.startswith("triton/")} == {
        "triton/GOOD/k.hsaco",
        "triton/GOOD/k.json",
        "triton/GOOD/__grp__k.json",
        "triton/S/s.hsaco",
        "triton/S/s.json",
        "triton/S/__grp__s.json",
        "triton/T/s.hsaco",
        "triton/T/s.json",
        "triton/T/__grp__s.json",
    }
    group = json.loads((target / "triton/S/__grp__s.json").read_text())
    assert group["child_paths"] == {name: str(target / "triton/S" / name) for name in ("s.hsaco", "s.json")}
    assert loaded.manifest == read_manifest(artifact)
    assert not list(target.rglob(".*"))


def repack(artifact, members):
    """Rewrites ``artifact`` to hold ``members``, its manifest listing them as a save would."""
    manifest = read_manifest(artifact)
    write(artifact / "members", members)
    with tarfile.open(artifact / ARCHIVE, "w") as tar:
        for name in members:
            tar.add(artifact / "members" / name, arcname=name)
    manifest["files"] = {
        name: {"sha256": hashlib.sha256(content.encode()).hexdigest(), "bytes": len(content.encode())}
        for name, content in members.items()
    }
    data = (artifact / ARCHIVE).read_bytes()
    manifest["archive"] |= {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    (artifact / "manifest.json").write_text(json.dumps(manifest))


@pytest.mark.parametrize(
    ("case", "words"),
    [
        ("late conflicting shard", "conflicting"),
        ("stray file", "complete Triton groups"),
        ("other cache", "complete Triton groups"),
        ("incomplete group", "complete Triton groups"),
        ("group naming no file", "names no file"),
        ("group naming only itself", "names itself"),
        ("group naming another entry", "not beside the group"),
        ("traversal", "plain relative path"),
        ("other shard binding", "shard"),
        ("corrupt archive", "sha256"),
        ("symlinked archive", "symlink"),
        ("same directory twice", "twice"),
    ],
)
def test_a_load_refuses_any_bad_triton_group_shard_and_writes_nothing(tmp_path, built, case, words):
    source, artifact = built
    save(artifact, caches(source), MI355X, binding=BINDING)
    good = shard(tmp_path, "1", {"S": "s"})
    bad = shard(tmp_path, "2", {"S": "other" if case == "late conflicting shard" else "s"})
    bound = BINDING | {"shard": "2"}
    if case == "stray file":
        write(tmp_path / "runner-2/triton", {"S/stray.txt": "stray"})
        bad = tmp_path / "unfiltered"
        save(bad, {"triton": tmp_path / "runner-2/triton"}, MI355X, binding=bound)
    elif case == "other cache":
        bad = tmp_path / "unfiltered"
        save(bad, caches(source), MI355X, binding=bound)
    elif case == "incomplete group":
        group = {"child_paths": {"s.hsaco": "/r/triton/S/s.hsaco"}}
        repack(bad, {"triton/S/__grp__s.json": json.dumps(group)})
    elif case == "group naming no file":
        repack(bad, {"triton/B/__grp__s.json": json.dumps({"child_paths": {}})})
    elif case == "group naming only itself":
        group = {"child_paths": {"__grp__s.json": "/r/triton/B/__grp__s.json"}}
        repack(bad, {"triton/B/__grp__s.json": json.dumps(group)})
    elif case == "group naming another entry":
        group = {"child_paths": {"s.hsaco": "/r/triton/T/s.hsaco"}}
        repack(bad, {"triton/S/__grp__s.json": json.dumps(group), "triton/S/s.hsaco": "s"})
    elif case == "traversal":
        repack(bad, {"triton/S/../../aiter-jit/module_x.so": "x"})
    elif case == "other shard binding":
        bound = BINDING | {"shard": "9"}
    elif case == "corrupt archive":
        with (bad / ARCHIVE).open("r+b") as stream:
            stream.seek(600)
            stream.write(b"X")
    elif case == "symlinked archive":
        (bad / ARCHIVE).rename(tmp_path / "elsewhere.tar")
        (bad / ARCHIVE).symlink_to(tmp_path / "elsewhere.tar")
    elif case == "same directory twice":
        bad = artifact
    target = tmp_path / "loaded"
    shards = {good: BINDING | {"shard": "1"}, bad: bound}
    with pytest.raises(ArtifactError, match=words):
        load(artifact, caches(target), MI355X, binding=BINDING, triton_groups=shards)
    assert not target.exists() or not files_under(target)
    assert not list(target.rglob(".aklr-restore-*"))


def test_snapshot_detects_replaced_library_with_identical_metadata(built):
    source, artifact = built
    module = source / "aiter-jit/module_gemm.so"
    before = snapshot(module.parent)
    stat = module.stat()
    module.write_bytes(b"change")
    os.utime(module, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    save(artifact, caches(source), MI355X, since={"aiter-jit": before})
    with tarfile.open(artifact / ARCHIVE) as archive:
        assert archive.extractfile("aiter-jit/module_gemm.so").read() == b"change"


@pytest.mark.parametrize("suffix", ["cache", "../cache"])
def test_load_checks_each_directory_before_following_parent_components(tmp_path, built, suffix):
    source, artifact = built
    save(artifact, caches(source), MI355X)
    outside = tmp_path / "outside"
    write(outside, {"dir/sentinel": "original"})
    link = tmp_path / "link"
    link.symlink_to(outside / "dir")
    with pytest.raises(ArtifactError, match="symlink"):
        load(artifact, caches(link / suffix), MI355X)
    assert files_under(outside) == {"dir/sentinel"}
    assert (outside / "dir/sentinel").read_text() == "original"


def test_public_api_writes_unversioned_manifests_and_reads_previous_archives(tmp_path, built):
    from aklr.core import aot

    source, artifact = built
    aot.save(artifact, caches(source), MI355X)
    manifest = read_manifest(artifact)
    assert "format" not in manifest
    manifest["format"] = 3
    manifest["binding"]["key_env"]["AITER_MAX_JOBS"] = hashlib.sha256(b"2").hexdigest()
    (artifact / "manifest.json").write_text(json.dumps(manifest))
    assert aot.load(artifact, caches(tmp_path / "restored"), MI355X).placed == 5
    manifest["format"] = 99
    (artifact / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ArtifactError):
        aot.load(artifact, caches(tmp_path / "other"), MI355X)


def test_missing_parent_before_dotdot_cannot_hide_a_symlink(tmp_path, built):
    source, artifact = built
    save(artifact, caches(source), MI355X)
    outside = tmp_path / "outside"
    write(outside, {"sentinel": "original"})
    link = tmp_path / "link"
    link.symlink_to(outside)
    missing = tmp_path / "missing"
    with pytest.raises(ArtifactError, match="symlink"):
        load(artifact, caches(missing / ".." / "link" / "cache"), MI355X)
    assert not missing.exists()
    assert files_under(outside) == {"sentinel"}
    assert (outside / "sentinel").read_text() == "original"
    loaded = load(artifact, caches(missing / ".." / "valid"), MI355X)
    assert loaded.placed == 5
    assert (tmp_path / "valid/aiter-jit/module_gemm.so").read_text() == "module"


def test_missing_parent_cannot_hide_an_occupied_cache(tmp_path, built):
    source, artifact = built
    save(artifact, caches(source), MI355X)
    existing = tmp_path / "existing"
    write(existing, {"triton/sentinel": "original"})
    with pytest.raises(ArtifactError, match="already holds files"):
        load(artifact, caches(tmp_path / "missing" / ".." / "existing"), MI355X)
    assert files_under(existing) == {"triton/sentinel"}
    assert (existing / "triton/sentinel").read_text() == "original"


def test_explicit_compute_unit_count_is_bound_to_the_artifact(tmp_path, built, monkeypatch):
    source, artifact = built
    monkeypatch.setenv("CU_NUM", "128")
    save(artifact, caches(source), MI355X)
    monkeypatch.setenv("CU_NUM", "256")
    with pytest.raises(ArtifactError, match="CU_NUM"):
        load(artifact, caches(tmp_path / "new"), MI355X)


def test_build_parallelism_does_not_change_cache_compatibility(tmp_path, built, monkeypatch):
    source, artifact = built
    monkeypatch.setenv("AITER_MAX_JOBS", "2")
    save(artifact, caches(source), MI355X)
    monkeypatch.setenv("AITER_MAX_JOBS", "1")
    assert load(artifact, caches(tmp_path / "restored"), MI355X).placed == 5


def test_failed_save_allows_retry_into_the_same_directory(built, monkeypatch):
    source, artifact = built
    with monkeypatch.context() as patch:

        def fail(*args, **kwargs):
            raise OSError("interrupted")

        patch.setattr(tarfile.TarFile, "addfile", fail)
        with pytest.raises(ArtifactError, match="interrupted"):
            save(artifact, caches(source), MI355X)
    assert not files_under(artifact)
    assert save(artifact, caches(source), MI355X).files == 5
