import hashlib
import importlib.util
import io
import json
import subprocess
import tarfile
from pathlib import Path

import pytest

EXECUTE = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/campaign/execute.py"
spec = importlib.util.spec_from_file_location("campaign_execute", EXECUTE)
execute = importlib.util.module_from_spec(spec)
spec.loader.exec_module(execute)
checkpoint = execute.checkpoint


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


def test_a_checkpoint_the_pod_no_longer_has_is_dropped(tmp_path):
    (tmp_path / "out/0").mkdir(parents=True)
    (tmp_path / "out/0/checkpoint.bin").write_bytes(b"sealed earlier")
    assert execute.download_checkpoints(
        None, [CAMPAIGN], MAIN_SHA, ENVIRON, set(), set(), tmp_path / "out", tmp_path
    ) == ([], set())
    assert not (tmp_path / "out/0").exists()
    assert (tmp_path / "checkpoints.json").read_text() == "[]\n"


def test_no_checkpoint_is_kept_without_the_key(tmp_path):
    unkeyed = {**ENVIRON, "SHEPHERD_CHECKPOINT_KEY": ""}
    assert execute.download_checkpoints(
        None, [CAMPAIGN], MAIN_SHA, unkeyed, {0}, {0}, tmp_path, tmp_path
    ) == ([], set())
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
    problems, harvested = execute.download_campaign_outputs(
        Pod(), [""], [expected], {"out/result.json"}, output, tmp_path
    )
    assert problems and not harvested and not (output / "result.json").exists()


class SealingPod:
    def download_file(self, remote, local):
        if "/0/" in remote:
            raise execute.client.SafeRequestError("lost")
        local.write_bytes(b"opaque checkpoint")


def test_the_listing_names_each_sealed_checkpoint_even_when_another_fails(tmp_path):
    (tmp_path / "out/2").mkdir(parents=True)
    (tmp_path / "out/2/checkpoint.bin").write_bytes(b"sealed earlier")
    problems, failed = execute.download_checkpoints(
        SealingPod(), [CAMPAIGN] * 3, MAIN_SHA, ENVIRON, {0, 1}, {0, 1, 2}, tmp_path / "out", tmp_path
    )
    assert len(problems) == 1 and "checkpoint/0/" in problems[0] and failed == {0}
    assert (tmp_path / "checkpoints.json").read_text() == "[1, 2]\n"
    assert sorted(path.name for path in (tmp_path / "out/1").iterdir()) == ["checkpoint.bin"]


class LostPod:
    """A pod whose campaign polls show ``checkpoints`` (index -> content, None for none) until its node is lost."""

    def __init__(self, polls):
        self.polls, self.files, self.downloads = polls, {}, []

    def run_command(self, operation, command, reply, data=None):
        return reply.fullmatch(b"launched-before\n" if reply is execute.UPLOAD_REPLY else b"started\n")

    def wait_for_worker(self, name, command, reply, observe):
        for checkpoints in self.polls:
            lines = b""
            for index, content in checkpoints.items():
                if content is not None:
                    self.files[index] = content
                    lines += f"{index} {hashlib.sha256(content).hexdigest()}\n".encode()
            observe(reply.fullmatch(b"running\n" + lines + b"phase 0 running\n"))
        raise execute.client.SafeRequestError("its scheduler job reached NODE_FAIL")

    def download_file(self, remote, local):
        index = int(remote.split("/")[-2])
        self.downloads.append(index)
        local.write_bytes(self.files[index])


def test_a_pod_lost_mid_loop_leaves_its_latest_round_resumable(tmp_path, monkeypatch):
    monkeypatch.setattr(execute, "log_message", lambda *args, **kwargs: None)
    campaign = tmp_path / "campaign"
    campaign.mkdir()
    pod = LostPod([{0: b"round 1"}, {0: b"round 1"}, {0: b"round 2"}])
    with pytest.raises(execute.client.SafeRequestError, match="NODE_FAIL"):
        execute.run_remote_campaigns(
            pod, "pod-0", b"", b"", [""], [CAMPAIGN], MAIN_SHA, ENVIRON, campaign, tmp_path
        )
    assert pod.downloads == [0, 0]
    assert (tmp_path / "checkpoints.json").read_text() == "[0]\n"
    resumed = {**CAMPAIGN, "resume": {"run_id": 77, "attempt": 2, "index": 0}}
    checkpoint.restore(resumed, MAIN_SHA, ENVIRON, tmp_path / "checkpoint", tmp_path / "restored.tar.gz")
    assert (tmp_path / "restored.tar.gz").read_bytes() == b"round 2"


def test_a_poll_without_the_checkpoint_keeps_the_last_one_sealed(tmp_path, monkeypatch):
    monkeypatch.setattr(execute, "log_message", lambda *args, **kwargs: None)
    campaign = tmp_path / "campaign"
    campaign.mkdir()
    pod = LostPod([{0: b"round 1"}, {0: None}])
    with pytest.raises(execute.client.SafeRequestError, match="NODE_FAIL"):
        execute.run_remote_campaigns(
            pod, "pod-0", b"", b"", [""], [CAMPAIGN], MAIN_SHA, ENVIRON, campaign, tmp_path
        )
    assert (tmp_path / "checkpoints.json").read_text() == "[0]\n"
    resumed = {**CAMPAIGN, "resume": {"run_id": 77, "attempt": 2, "index": 0}}
    checkpoint.restore(resumed, MAIN_SHA, ENVIRON, tmp_path / "checkpoint", tmp_path / "restored.tar.gz")
    assert (tmp_path / "restored.tar.gz").read_bytes() == b"round 1"


class EndedPod:
    """A pod whose campaign sealed ``b"round 1"``, then ended and removed its own checkpoint."""

    def __init__(self, outputs_arrive):
        self.outputs_arrive = outputs_arrive

    def run_command(self, operation, command, reply, data=None):
        if reply is execute.REPORT_REPLY:
            listed = "".join(f"out/{name}\n" for name in execute.CAMPAIGN_ARTIFACT_FILES)
            return reply.fullmatch(f"{execute.CAMPAIGN_UID}\n{listed}listed\n".encode())
        return reply.fullmatch(b"launched-before\n" if reply is execute.UPLOAD_REPLY else b"started\n")

    def wait_for_worker(self, name, command, reply, observe):
        digest = hashlib.sha256(b"round 1").hexdigest()
        observe(reply.fullmatch(f"running\n0 {digest}\n".encode()))
        return 0

    def download_file(self, remote, local):
        if remote.endswith("/checkpoint.tar.gz"):
            local.write_bytes(b"round 1")
        elif not self.outputs_arrive:
            raise execute.client.SafeRequestError("its scheduler job reached NODE_FAIL")
        elif remote.endswith("/result.json"):
            result = {key: CAMPAIGN[key] for key in ("id", "issue", "target")}
            local.write_text(json.dumps(result | {"steps": []}))
        else:
            local.write_text("")


@pytest.mark.parametrize(("outputs_arrive", "listing"), [(False, "[0]\n"), (True, "[]\n")])
def test_an_ended_campaign_keeps_its_checkpoint_until_its_outputs_arrive(
    tmp_path, monkeypatch, outputs_arrive, listing
):
    monkeypatch.setattr(execute, "log_message", lambda *args, **kwargs: None)
    campaign = tmp_path / "campaign"
    campaign.mkdir()
    execute.run_remote_campaigns(
        EndedPod(outputs_arrive), "pod-0", b"", b"", [""], [CAMPAIGN], MAIN_SHA, ENVIRON, campaign, tmp_path
    )
    assert (tmp_path / "checkpoints.json").read_text() == listing
    assert (tmp_path / "checkpoint/0").exists() is not outputs_arrive


def load_collector():
    path = EXECUTE.parent / "pod/collect_outputs.py"
    module_spec = importlib.util.spec_from_file_location("campaign_collect_outputs", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def test_the_pod_snapshot_keeps_the_latest_checkpoint_until_the_campaign_ends(tmp_path, monkeypatch):
    collector = load_collector()
    copies = []

    def copy_as_user(uid, source, target, max_bytes):
        if not Path(source).is_file():
            return False
        copies.append(Path(source).name)
        target.write_bytes(Path(source).read_bytes())
        return True

    monkeypatch.setattr(collector, "copy_as_user", copy_as_user)
    out, staged = tmp_path / "out", tmp_path / "staged"
    out.mkdir()

    def write(content):
        (out / "checkpoint.tar.gz").write_bytes(content)
        (out / "checkpoint.sha256").write_text(hashlib.sha256(content).hexdigest() + "\n")
        return hashlib.sha256(content).hexdigest()

    assert collector.snapshot_checkpoint(1000, str(out), staged) is None
    first = write(b"round 1")
    assert collector.snapshot_checkpoint(1000, str(out), staged) == first
    assert collector.snapshot_checkpoint(1000, str(out), staged) == first
    assert copies.count("checkpoint.tar.gz") == 1
    second = write(b"round 2")
    assert collector.snapshot_checkpoint(1000, str(out), staged) == second
    assert (staged / "checkpoint.tar.gz").read_bytes() == b"round 2"
    (out / "checkpoint.sha256").unlink()
    (out / "checkpoint.tar.gz").unlink()
    assert collector.snapshot_checkpoint(1000, str(out), staged) == second
    assert (staged / "checkpoint.tar.gz").read_bytes() == b"round 2"
    assert collector.snapshot_checkpoint(1000, str(out), staged, final=True) is None
    assert not (staged / "checkpoint.tar.gz").exists()


def write_pod_checkpoint(out, content):
    (out / "checkpoint.tar.gz").write_bytes(content)
    (out / "checkpoint.sha256").write_text(hashlib.sha256(content).hexdigest() + "\n")


@pytest.mark.parametrize("unreadable", ["checkpoint.sha256", "checkpoint.tar.gz"])
def test_a_final_read_that_fails_keeps_the_last_snapshot(tmp_path, monkeypatch, unreadable):
    collector = load_collector()
    failing = set()

    def copy_as_user(uid, source, target, max_bytes):
        if Path(source).name in failing:
            return False
        target.write_bytes(Path(source).read_bytes())
        return True

    monkeypatch.setattr(collector, "copy_as_user", copy_as_user)
    out, staged = tmp_path / "out", tmp_path / "staged"
    out.mkdir()
    write_pod_checkpoint(out, b"round 1")
    collector.snapshot_checkpoint(1000, str(out), staged)
    write_pod_checkpoint(out, b"finalized")
    failing.add(unreadable)
    assert collector.snapshot_checkpoint(1000, str(out), staged, final=True) == (
        hashlib.sha256(b"round 1").hexdigest()
    )
    assert (staged / "checkpoint.tar.gz").read_bytes() == b"round 1"


def test_a_final_read_takes_the_campaigns_own_checkpoint(tmp_path, monkeypatch):
    collector = load_collector()

    def copy_as_user(uid, source, target, max_bytes):
        target.write_bytes(Path(source).read_bytes())
        return True

    monkeypatch.setattr(collector, "copy_as_user", copy_as_user)
    out, staged = tmp_path / "out", tmp_path / "staged"
    out.mkdir()
    write_pod_checkpoint(out, b"round 1")
    collector.snapshot_checkpoint(1000, str(out), staged)
    # A campaign stopped between writing its checkpoint and its digest leaves the older digest.
    (out / "checkpoint.tar.gz").write_bytes(b"round 2")
    assert collector.snapshot_checkpoint(1000, str(out), staged, final=True) == (
        hashlib.sha256(b"round 2").hexdigest()
    )
    assert (staged / "checkpoint.tar.gz").read_bytes() == b"round 2"


class Artifacts:
    def __init__(self, names):
        self.names = names

    def request(self, method, path):
        return {"artifacts": [{"name": name} for name in self.names]}


@pytest.mark.parametrize(
    ("listing", "index", "count", "artifacts", "refusal"),
    [
        ("[0, 3]\n", 3, 4, [], None),
        ("[0, 3]\n", 1, 4, ["campaign-checkpoint-2"], "saved no checkpoint 1"),
        ("[]\n", 0, 1, ["campaign-checkpoint-2"], "saved no checkpoint 0"),
        ('[0, "1"]\n', 0, 2, [], "not an ordered list"),
        ("[1, 0]\n", 0, 2, [], "not an ordered list"),
        (None, 0, 1, ["campaign-checkpoint-2"], None),
        (None, 0, 1, [], "has 0 unexpired artifacts"),
        (None, 1, 2, ["campaign-checkpoint-2"], "lists no saved checkpoints"),
    ],
)
def test_a_resume_needs_its_index_in_the_runs_checkpoint_listing(
    tmp_path, listing, index, count, artifacts, refusal
):
    path = tmp_path / "previous-checkpoints/checkpoints.json"
    if listing is not None:
        path.parent.mkdir()
        path.write_text(listing)
    resume = {"run_id": 77, "attempt": 2, "index": index}
    if refusal is None:
        checkpoint.check_saved(Artifacts(artifacts), resume, count, path)
    else:
        with pytest.raises(ValueError, match=refusal):
            checkpoint.check_saved(Artifacts(artifacts), resume, count, path)


def test_a_linked_listing_is_refused(tmp_path):
    (tmp_path / "real.json").write_text("[0]\n")
    (tmp_path / "checkpoints.json").symlink_to(tmp_path / "real.json")
    with pytest.raises(ValueError, match="not a file"):
        checkpoint.check_saved(
            None, {"run_id": 77, "attempt": 2, "index": 0}, 1, tmp_path / "checkpoints.json"
        )


def test_a_pod_takes_as_many_campaigns_as_check_wrote(tmp_path):
    campaign = tmp_path / "campaign"
    for index in range(11):
        (campaign / str(index)).mkdir(parents=True)
        (campaign / str(index) / "spec.json").write_text("{}\n")
    (campaign / "container.env").write_text(f"MAIN_SHA={MAIN_SHA}\n")
    files, subdirs = execute.collect_campaign_inputs(campaign)
    assert subdirs == [str(index) for index in range(11)]
    assert files[-1] == "10/spec.json"


NOW = 1_800_000_000


@pytest.mark.parametrize(
    ("pod_left_minutes", "deadline_minutes", "loop_hours", "count", "timeout"),
    [
        (360, None, 6, 1, 330),
        (300, None, 6, 1, 270),
        (360, 200, 6, 1, 170),
        (360, None, 6, 2, 330),
        (300, None, 6, 2, 270),
        (259, None, 6, 2, None),
        (149, None, 6, 1, 119),
        (140, None, 6, 1, None),
        (360, 140, 6, 1, None),
    ],
)
def test_the_campaigns_get_what_is_left_of_the_pod_and_the_deadline(
    tmp_path, pod_left_minutes, deadline_minutes, loop_hours, count, timeout
):
    campaign = tmp_path / "campaign"
    campaign.mkdir()
    env = f"MAIN_SHA={MAIN_SHA}\nTIMEOUT_MINUTES=330\nPOD_GPUS=8\n"
    (campaign / "container.env").write_text(env)
    deadline = None
    if deadline_minutes:
        deadline = execute.datetime.fromtimestamp(NOW + deadline_minutes * 60, execute.timezone.utc)
        deadline = deadline.strftime("%Y-%m-%dT%H:%M:%SZ")
    specs = [{**CAMPAIGN, "deadline": deadline, "loop_hours": loop_hours}] * count
    pod_end = NOW + pod_left_minutes * 60
    if timeout is None:
        with pytest.raises(execute.client.SafeRequestError, match="under the 60 minutes"):
            execute.fit_campaigns_to_pod(campaign, specs, pod_end, NOW)
        assert (campaign / "container.env").read_text() == env
    else:
        execute.fit_campaigns_to_pod(campaign, specs, pod_end, NOW)
        assert (campaign / "container.env").read_text() == env.replace("330", str(timeout))


@pytest.mark.parametrize("start", ["2027-01-15T00:00:00", "2027-01-15T00:00:00Z"])
def test_the_pod_ends_its_safe_timeout_after_it_started(monkeypatch, start):
    details = {"startTime": start, "timeout": 21600}
    monkeypatch.setattr(execute.ssh, "fetch_safe_user_id", lambda api_client: "user")
    monkeypatch.setattr(execute.workload, "fetch_verified_workload", lambda *args: details)
    started = execute.datetime(2027, 1, 15, tzinfo=execute.timezone.utc).timestamp()
    assert execute.read_pod_end(None, {}, "w", "n", "s") == started + 21600


def test_a_listing_reached_through_a_linked_folder_is_refused(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "real/checkpoints.json").write_text("[0]\n")
    (tmp_path / "previous-checkpoints").symlink_to(tmp_path / "real")
    resume = {"run_id": 77, "attempt": 2, "index": 0}
    with pytest.raises(ValueError, match="not a file"):
        checkpoint.check_saved(None, resume, 1, tmp_path / "previous-checkpoints/checkpoints.json")
    assert (tmp_path / "real/checkpoints.json").read_text() == "[0]\n"
    checkpoint.check_saved(None, resume, 1, tmp_path / "real/checkpoints.json")


def test_a_failed_seal_or_listing_leaves_no_partial_or_stale_metadata(tmp_path, monkeypatch):
    produced = tmp_path / "produced.tar.gz"
    produced.write_bytes(b"opaque checkpoint")

    def fail_replace(*args):
        raise OSError("full")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="full"):
        checkpoint.seal(produced, CAMPAIGN, MAIN_SHA, ENVIRON, 0, tmp_path / "checkpoint")
    assert list((tmp_path / "checkpoint/0").iterdir()) == []
    with pytest.raises(OSError, match="full"):
        checkpoint.write_listing(tmp_path / "checkpoint", tmp_path / "checkpoints.json")
    assert sorted(path.name for path in tmp_path.iterdir()) == ["checkpoint"]
    monkeypatch.undo()
    (tmp_path / "checkpoints.json").write_text("[0, 5]\n")
    checkpoint.write_listing(tmp_path / "checkpoint", tmp_path / "checkpoints.json")
    assert (tmp_path / "checkpoints.json").read_text() == "[]\n"
