# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The servers' view of a hub that writes no refs: a repository's only snapshot is its main."""

from __future__ import annotations

import pytest
from utils.files import hub_view

ONLY = "d0d8bc2e" + "0" * 32
PINNED = "f831ab66" + "0" * 32


def repository(hub, name, revisions, refs=None):
    """A hub repository as huggingface_hub writes it: each snapshot's config.json links into the blobs."""
    repo = hub / f"models--{name.replace('/', '--')}"
    (repo / "blobs").mkdir(parents=True)
    for revision in revisions:
        (repo / "blobs" / revision).write_text(f'{{"revision": "{revision}"}}')
        (repo / "snapshots" / revision).mkdir(parents=True)
        (repo / "snapshots" / revision / "config.json").symlink_to(f"../../blobs/{revision}")
    for ref, revision in (refs or {}).items():
        (repo / "refs" / ref).parent.mkdir(parents=True, exist_ok=True)
        (repo / "refs" / ref).write_text(revision)
    return repo


def test_a_repository_without_refs_gets_its_only_snapshot_as_main(tmp_path):
    hub, view = tmp_path / "hub", tmp_path / "work/hf-hub"
    draft = repository(hub, "Inferact/Kimi-K3-DSpark", [ONLY], {"pr/1": ONLY})
    pinned = repository(hub, "moonshotai/Kimi-K3", [PINNED], {"main": PINNED})
    ambiguous = repository(hub, "RadixArk/Kimi-K3-DSpark", [ONLY, PINNED])
    (hub / "datasets--org--traces").mkdir()
    (hub / ".locks").mkdir()
    (view / "stale").mkdir(parents=True)

    assert hub_view(hub, view) == view
    assert sorted(path.name for path in view.iterdir()) == sorted(path.name for path in hub.iterdir())
    seen = view / draft.name
    assert (seen / "refs/main").read_text() == ONLY and (seen / "refs/pr/1").read_text() == ONLY
    assert (seen / "snapshots" / ONLY / "config.json").read_text() == f'{{"revision": "{ONLY}"}}'
    assert not (draft / "refs/main").exists()
    # a repository with its own main, one with no single snapshot, and every other entry are the hub's own
    for entry in (pinned, ambiguous, hub / "datasets--org--traces", hub / ".locks"):
        assert (view / entry.name).resolve() == entry.resolve()
    assert not (view / ambiguous.name / "refs").exists()


def test_huggingface_hub_resolves_a_draft_named_without_a_revision_through_the_view(tmp_path):
    """Offline, as the frameworks load a draft model they name by repository."""
    huggingface_hub = pytest.importorskip("huggingface_hub")
    errors = pytest.importorskip("huggingface_hub.errors")
    hub = tmp_path / "hub"
    repository(hub, "Inferact/Kimi-K3-DSpark", [ONLY])
    load = {"repo_id": "Inferact/Kimi-K3-DSpark", "filename": "config.json", "local_files_only": True}
    with pytest.raises(errors.LocalEntryNotFoundError, match="disk cache"):
        huggingface_hub.hf_hub_download(cache_dir=hub, **load)
    path = huggingface_hub.hf_hub_download(cache_dir=hub_view(hub, tmp_path / "hf-hub"), **load)
    assert open(path).read() == f'{{"revision": "{ONLY}"}}'
