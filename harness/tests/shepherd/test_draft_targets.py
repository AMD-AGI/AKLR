"""A campaign target whose schema is on no commit yet, against this checkout's AKLR, CPU only: the check, the pod and the
summary each make it from its rows and the schema they are drafted from, and must make the one the target names."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "harness/automations/shepherd/scripts"))

from campaign import manager
from campaign.runtime import campaign_io


@pytest.fixture(scope="module")
def target():
    """A target that measures one new row with the kernel of a committed plain gemm."""
    query = ["git", "grep", "-l", '"contract_id": "gemm@1.0"', "--", "aklr/plugins/*/impls/flydsl/*.json"]
    for source in subprocess.run(query, cwd=REPO, capture_output=True, text=True, check=True).stdout.split():
        if json.loads((REPO / source).read_text())["kernel"].get("sources"):
            break
    rows = [{"axes": {"m": 12345}}]
    path, _ = campaign_io.draft_schema(source, (REPO / source).read_text(), rows)
    return {"schema": path, "points": [{"m": 12345}], "draft": {"from": source, "rows": rows}}


def test_the_check_makes_the_draft_from_the_baseline(target):
    item = {"target": target, "mode": "reoptimize"}
    assert manager.campaign_validation_errors(item, REPO, None) == ([], 1)
    for change, why in (
        ({"draft": target["draft"] | {"rows": [{"axes": {"m": 12346}}]}}, "the draft's rows make"),
        ({"draft": target["draft"] | {"rows": [{"axes": {"m": 0}}]}}, "the draft of"),
        ({"draft": {"from": target["schema"], "rows": target["draft"]["rows"]}}, "is not a schema file"),
        ({"points": [{"m": 1}]}, "m"),  # a scored Point that is no row
    ):
        reasons, _ = manager.campaign_validation_errors(item | {"target": target | change}, REPO, None)
        assert reasons and why in reasons[0]
    assert manager.campaign_validation_errors(item | {"mode": "new"}, REPO, None)[0]


def test_the_pod_starts_from_the_drafted_schemas_kernel_on_its_rows_alone(target, tmp_path):
    path = campaign_io.write_target_schema({"target": target, "mode": "reoptimize"}, REPO, tmp_path)
    prepared = json.loads(Path(path).read_text())
    assert [w["axes"] for w in prepared["workloads"]] == [{"m": 12345}] and not prepared["kernel"]["sources"]
    assert Path(path).parent == tmp_path / Path(target["schema"]).parent
    started = {f.name: f.read_text() for f in (tmp_path / "starting_kernel").iterdir()}
    source = json.loads((REPO / target["draft"]["from"]).read_text())["kernel"]["sources"]
    assert started == {Path(f["path"]).name: f["content"] for f in source}
    assert json.loads((tmp_path / "points.json").read_text()) == [{"m": 12345}]


def test_a_result_is_summarized_on_the_drafts_rows(target, tmp_path):
    base = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()
    spec = {"target": target, "mode": "reoptimize", "backend": "flydsl"}
    summary = campaign_io.summarize_validation(spec, tmp_path, REPO, base)
    assert summary["missing_points"] == [{"m": 12345}]  # nothing delivered yet: its Points, not the source's
