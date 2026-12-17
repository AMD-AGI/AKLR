import importlib.util
import io
import subprocess
import tarfile
from pathlib import Path

import pytest

EXECUTE = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/campaign/execute.py"
spec = importlib.util.spec_from_file_location("campaign_execute", EXECUTE)
execute = importlib.util.module_from_spec(spec)
spec.loader.exec_module(execute)
checkpoint = execute.checkpoint


@pytest.mark.parametrize("code,stdout,retry", [(1, b"", True), (1, b"garbage\n", True), (94, b"", False)])
def test_status_read_retries_an_interrupted_poll_only(monkeypatch, code, stdout, retry):
    client = object.__new__(execute.ssh.PodSshClient)
    replies = iter([(code, stdout), (0, b"ended 1\n")])
    monkeypatch.setattr(client, "run_ssh_command", lambda *_: next(replies))
    monkeypatch.setattr(execute.ssh.time, "sleep", lambda _: None)
    if retry:
        assert execute.wait_for_campaign(client, None) == 1
    else:
        with pytest.raises(execute.client.SafeRequestError, match="exited 94"):
            execute.wait_for_campaign(client, None)


def test_a_command_with_side_effects_is_not_retried_on_exit_1(monkeypatch):
    client = object.__new__(execute.ssh.PodSshClient)
    calls = []
    monkeypatch.setattr(client, "run_ssh_command", lambda *args: calls.append(args) or (1, b"garbage\n"))
    with pytest.raises(execute.client.SafeRequestError, match="exited 1"):
        client.run_command("starting the campaign", "start", execute.START_REPLY, b"secrets\n")
    assert len(calls) == 1


def test_a_running_poll_hands_over_each_snapshot_it_lists(monkeypatch):
    client = object.__new__(execute.ssh.PodSshClient)
    replies = iter([(0, b"running\n"), (0, b"running\n0\n2\n"), (0, b"ended 0\n")])
    monkeypatch.setattr(client, "run_ssh_command", lambda *_: next(replies))
    monkeypatch.setattr(execute.time, "sleep", lambda _: None)
    kept = []
    assert execute.wait_for_campaign(client, kept.append) == 0
    assert kept == [set(), {0, 2}]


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


def seal_into_prior(tmp_path, content):
    produced = tmp_path / "produced.tar.gz"
    produced.write_bytes(content)
    checkpoint.seal(produced, CAMPAIGN, MAIN_SHA, ENVIRON, 1, tmp_path / "prior")
    return tmp_path / "prior"


RESUMED = {**CAMPAIGN, "id": "c88", "resume": {"run_id": 77, "attempt": 2, "index": 1}}


def test_a_sealed_checkpoint_restores_only_into_its_own_campaign(tmp_path):
    content = b"opaque checkpoint" * 100
    prior = seal_into_prior(tmp_path, content)
    sealed = (prior / "1/checkpoint.bin").read_bytes()
    assert content not in sealed and not (tmp_path / "produced.tar.gz").exists()
    assert [path.name for path in prior.rglob("*") if path.is_file()] == ["checkpoint.bin"]
    checkpoint.restore(RESUMED, MAIN_SHA, ENVIRON, prior, tmp_path / "restored.tar.gz")
    assert (tmp_path / "restored.tar.gz").read_bytes() == content
    for changed, main_sha in [
        ({"goal": "smaller"}, MAIN_SHA),
        ({"target": {"schema": "aklr/a/schema.json", "points": ["p2"]}}, MAIN_SHA),
        ({"backend": "gluon"}, MAIN_SHA),
        ({"max_rounds": 9}, MAIN_SHA),
        ({"roofline_target": 0.9}, MAIN_SHA),
        ({"resume": {"run_id": 77, "attempt": 1, "index": 1}}, MAIN_SHA),
        ({}, "b" * 40),
    ]:
        destination = tmp_path / "rejected.tar.gz"
        with pytest.raises(ValueError, match="not this campaign's"):
            checkpoint.restore({**RESUMED, **changed}, main_sha, ENVIRON, prior, destination)
        assert not destination.exists()


@pytest.mark.parametrize("linked", ["prior", "prior/1", "prior/1/checkpoint.bin"])
def test_a_restore_refuses_a_link_anywhere_under_the_prior_directory(tmp_path, linked):
    (tmp_path / "real").mkdir()
    real = seal_into_prior(tmp_path / "real", b"opaque checkpoint")
    prior = tmp_path / "prior"
    if linked == "prior":
        prior.symlink_to(real)
    elif linked == "prior/1":
        prior.mkdir()
        (prior / "1").symlink_to(real / "1")
    else:
        (prior / "1").mkdir(parents=True)
        (prior / "1/checkpoint.bin").symlink_to(real / "1/checkpoint.bin")
    with pytest.raises(ValueError, match="reached through a link"):
        checkpoint.restore(RESUMED, MAIN_SHA, ENVIRON, prior, tmp_path / "restored.tar.gz")
    assert not (tmp_path / "restored.tar.gz").exists()
    checkpoint.restore(RESUMED, MAIN_SHA, ENVIRON, real, tmp_path / "restored.tar.gz")
    assert (tmp_path / "restored.tar.gz").read_bytes() == b"opaque checkpoint"


def test_a_checkpoint_sealed_while_running_is_not_fetched_again(tmp_path):
    (tmp_path / "out/0").mkdir(parents=True)
    (tmp_path / "out/0/checkpoint.bin").write_bytes(b"sealed earlier")
    available = {"checkpoint/0/checkpoint.tar.gz"}
    assert (
        execute.download_checkpoints(
            None, [CAMPAIGN], MAIN_SHA, ENVIRON, available, tmp_path / "out", tmp_path
        )
        == []
    )
    assert (tmp_path / "out/0/checkpoint.bin").read_bytes() == b"sealed earlier"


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
    restored = execute.restore_checkpoints([""], [resumed], MAIN_SHA, ENVIRON, tmp_path / "prior", tmp_path)
    assert restored == {"checkpoint.tar.gz": tmp_path / "restored-0.tar.gz"}
    assert calls[0][3] == tmp_path / "prior"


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


def test_result_from_another_target_is_not_harvested(tmp_path):
    class Pod:
        def download_file(self, remote, local):
            local.write_text('{"id":"c42","issue":"5","target":{"schema":"wrong"}}')

    expected = {"id": "c42", "issue": "5", "target": {"schema": "gemm"}}
    output = tmp_path / "out"
    problems = execute.download_campaign_outputs(
        Pod(), [""], [expected], {"out/result.json"}, output, tmp_path
    )
    assert problems and not (output / "result.json").exists()
