import importlib.util
import io
import subprocess
import tarfile
import zipfile
from pathlib import Path

import pytest

EXECUTE = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/campaign/execute.py"
spec = importlib.util.spec_from_file_location("campaign_execute", EXECUTE)
execute = importlib.util.module_from_spec(spec)
spec.loader.exec_module(execute)
checkpoint = execute.checkpoint


@pytest.mark.parametrize("code,retry", [(1, True), (94, False)])
def test_status_read_retries_an_interrupted_poll_only(monkeypatch, code, retry):
    client = object.__new__(execute.ssh.PodSshClient)
    replies = iter([(code, b""), (0, b"ended 1\n")])
    monkeypatch.setattr(client, "run_ssh_command", lambda *_: next(replies))
    monkeypatch.setattr(execute.ssh.time, "sleep", lambda _: None)
    if retry:
        assert execute.wait_for_campaign(client) == 1
    else:
        with pytest.raises(execute.client.SafeRequestError, match="exited 94"):
            execute.wait_for_campaign(client)


MAIN_SHA = "a" * 40
ENVIRON = {
    "SHEPHERD_CHECKPOINT_KEY": "11" * 32,
    "GITHUB_REPOSITORY": "org/repo",
    "GITHUB_RUN_ID": "77",
    "GITHUB_RUN_ATTEMPT": "2",
    "GH_TOKEN": "token",
}
CAMPAIGN = {
    "id": "c77-1",
    "issue": "5",
    "goal": "faster",
    "target": {"schema": "aklr/a/schema.json", "points": ["p1"]},
    "mode": "new",
    "backend": "triton",
    "max_rounds": 8,
    "roofline_target": 0.8,
    "resume": None,
}


def seal_and_pack(tmp_path, content):
    produced = tmp_path / "produced.tar.gz"
    produced.write_bytes(content)
    checkpoint.seal(produced, CAMPAIGN, MAIN_SHA, ENVIRON, 1, tmp_path / "checkpoint")
    packed = tmp_path / "artifact.zip"
    with zipfile.ZipFile(packed, "w") as archive:
        for path in (tmp_path / "checkpoint").rglob("*"):
            archive.write(path, path.relative_to(tmp_path / "checkpoint").as_posix())
    return packed


@pytest.fixture
def fake_artifact(monkeypatch):
    def use(packed):
        monkeypatch.setattr(
            checkpoint, "find_artifact", lambda client, run_id, attempt: {"run": (run_id, attempt)}
        )
        monkeypatch.setattr(
            checkpoint,
            "download_artifact",
            lambda client, artifact, max_bytes, path: path.write_bytes(packed.read_bytes()),
        )

    return use


def test_a_sealed_checkpoint_restores_only_into_its_own_campaign(tmp_path, fake_artifact):
    content = b"opaque checkpoint" * 100
    fake_artifact(seal_and_pack(tmp_path, content))
    sealed = (tmp_path / "checkpoint/1/checkpoint.bin").read_bytes()
    assert content not in sealed and not (tmp_path / "produced.tar.gz").exists()
    assert [path.name for path in (tmp_path / "checkpoint").rglob("*") if path.is_file()] == [
        "checkpoint.bin"
    ]
    resumed = {**CAMPAIGN, "id": "c88", "resume": {"run_id": 77, "attempt": 2, "index": 1}}
    work = tmp_path / "work"
    work.mkdir()
    checkpoint.restore(resumed, MAIN_SHA, ENVIRON, work, 1, work / "restored.tar.gz")
    assert (work / "restored.tar.gz").read_bytes() == content
    for changed, main_sha in [
        ({"goal": "smaller"}, MAIN_SHA),
        ({"target": {"schema": "aklr/a/schema.json", "points": ["p2"]}}, MAIN_SHA),
        ({"backend": "gluon"}, MAIN_SHA),
        ({"max_rounds": 9}, MAIN_SHA),
        ({"roofline_target": 0.9}, MAIN_SHA),
        ({"resume": {"run_id": 77, "attempt": 1, "index": 1}}, MAIN_SHA),
        ({}, "b" * 40),
    ]:
        work = tmp_path / f"work-{len(list(tmp_path.glob('work-*')))}"
        work.mkdir()
        with pytest.raises(ValueError, match="not this campaign's"):
            checkpoint.restore({**resumed, **changed}, main_sha, ENVIRON, work, 1, work / "restored.tar.gz")
        assert not (work / "restored.tar.gz").exists()


def test_no_checkpoint_is_kept_without_the_key(tmp_path):
    available = {"checkpoint/0/checkpoint.tar.gz"}
    unkeyed = {**ENVIRON, "SHEPHERD_CHECKPOINT_KEY": ""}
    assert (
        execute.download_checkpoints(None, [CAMPAIGN], MAIN_SHA, unkeyed, available, tmp_path, tmp_path) == []
    )
    produced = tmp_path / "produced.tar.gz"
    produced.write_bytes(b"secret")
    with pytest.raises(ValueError, match="SHEPHERD_CHECKPOINT_KEY"):
        checkpoint.seal(
            produced, CAMPAIGN, MAIN_SHA, {**ENVIRON, "SHEPHERD_CHECKPOINT_KEY": "12"}, 0, tmp_path / "out"
        )
    assert not (tmp_path / "out").exists()


def test_a_restored_checkpoint_is_uploaded_beside_its_spec(tmp_path):
    campaign = tmp_path / "campaign"
    (campaign / "0").mkdir(parents=True)
    (campaign / "container.env").write_text(f"MAIN_SHA={MAIN_SHA}\n")
    (campaign / "0/spec.json").write_text("{}\n")
    restored = tmp_path / "restored.tar.gz"
    restored.write_bytes(b"checkpoint")
    upload = execute.build_upload_archive(
        campaign, ["container.env", "0/spec.json"], {"0/checkpoint.tar.gz": restored}
    )
    with tarfile.open(fileobj=io.BytesIO(upload)) as archive:
        member = archive.getmember("campaign/0/checkpoint.tar.gz")
        assert (member.isfile(), member.mode, archive.extractfile(member).read()) == (
            True,
            0o600,
            b"checkpoint",
        )
    assert execute.read_main_sha(campaign) == MAIN_SHA


def test_a_single_campaign_may_resume_from_a_shared_pod(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(checkpoint, "restore", lambda *args: calls.append(args))
    resumed = {**CAMPAIGN, "resume": {"run_id": 77, "attempt": 2, "index": 3}}
    restored = execute.restore_checkpoints([""], [resumed], MAIN_SHA, ENVIRON, tmp_path)
    assert restored == {"checkpoint.tar.gz": tmp_path / "restored-0.tar.gz"}
    assert calls[0][4] == execute.manager.max_campaigns_per_gpu()


def test_the_pod_lists_only_outputs_reached_without_links(tmp_path, monkeypatch):
    monkeypatch.setattr(execute, "POD_DIR", str(tmp_path))
    (tmp_path / "uid").write_text("65534")
    (tmp_path / "campaign/out").mkdir(parents=True)
    (tmp_path / "campaign/out/result.json").write_text("{}")
    (tmp_path / "campaign/checkpoint/0").mkdir(parents=True)
    (tmp_path / "campaign/checkpoint/0/checkpoint.tar.gz").write_bytes(b"x")
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere/checkpoint.tar.gz").write_bytes(b"x")
    (tmp_path / "campaign/checkpoint/1").symlink_to(tmp_path / "elsewhere")
    candidates = ["out/result.json", "checkpoint/0/checkpoint.tar.gz", "checkpoint/1/checkpoint.tar.gz"]
    listed = subprocess.run(
        ["bash", "-c", execute.build_output_report_command(candidates)], capture_output=True, check=True
    ).stdout
    assert execute.REPORT_REPLY.fullmatch(listed)
    assert listed.decode().splitlines() == ["65534", *candidates[:2], "listed"]
