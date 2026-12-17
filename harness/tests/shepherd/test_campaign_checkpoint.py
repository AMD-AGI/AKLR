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
COLLECTOR = EXECUTE.parent / "pod/collect_outputs.py"
collector_spec = importlib.util.spec_from_file_location("collect_outputs", COLLECTOR)
collector = importlib.util.module_from_spec(collector_spec)
collector_spec.loader.exec_module(collector)


@pytest.mark.parametrize("code,stdout,retry", [(1, b"", True), (1, b"garbage\n", True), (94, b"", False)])
def test_status_read_retries_an_interrupted_poll_only(monkeypatch, code, stdout, retry):
    client = object.__new__(execute.ssh.PodSshClient)
    replies = iter([(code, stdout), (0, b"ended 1\n")])
    monkeypatch.setattr(client, "run_ssh_command", lambda *_: next(replies))
    monkeypatch.setattr(execute.ssh.time, "sleep", lambda _: None)
    if retry:
        assert execute.wait_for_campaign(client, None, 1) == 1
    else:
        with pytest.raises(execute.client.SafeRequestError, match="exited 94"):
            execute.wait_for_campaign(client, None, 1)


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
    assert execute.wait_for_campaign(client, kept.append, 1) == 0
    assert kept == [set(), {0, 2}]


@pytest.mark.parametrize(
    ("last", "code"),
    [(b"ended 0\n0 running\n0 validating\n0 finished\n1 running\n1 finished\n", 0), (b"lost\n", None)],
)
def test_each_targets_new_phase_is_published_once_in_order(monkeypatch, last, code):
    client = object.__new__(execute.ssh.PodSshClient)
    polls = [b"running\n0 running\n", b"running\n0\n0 running\n0 validating\n1 running\n2 running\n", last]
    replies = iter((0, reply) for reply in polls)
    monkeypatch.setattr(client, "run_ssh_command", lambda *_: next(replies))
    monkeypatch.setattr(execute.time, "sleep", lambda _: None)
    published = []
    monkeypatch.setattr(execute, "notify", lambda phase, index: published.append((phase, index)))

    assert execute.wait_for_campaign(client, lambda indices: None, 2) == code
    assert published == [("running", 0), ("validating", 0), ("running", 1), ("finished", 0), ("finished", 1)]


def test_the_pod_lists_recorded_phases_and_root_recorded_ends(monkeypatch, tmp_path, capsys):
    dirs, finished = tmp_path / "campaign_dirs", tmp_path / "finished"
    dirs.write_text("/w/0\n/w/1\n/w/2\n")
    finished.write_text("0\n")
    recorded = {"/w/0/out/phases": b"validating\nrunning\nrunning\nforged\n", "/w/1/out/phases": b"running\n"}

    def read_as_user(uid, source, max_bytes, stdout):
        found = source in recorded
        return subprocess.CompletedProcess([], 0 if found else 1, recorded.get(source, b""))

    monkeypatch.setattr(collector, "read_as_user", read_as_user)
    argv = ["phases", "--uid", "65534", "--dirs", str(dirs), "--finished", str(finished)]

    assert collector.main(argv) == 0
    assert capsys.readouterr().out == "0 running\n0 validating\n0 finished\n1 running\n"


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


class SealingPod:
    def download_file(self, remote, local):
        if "/0/" in remote:
            raise execute.client.SafeRequestError("lost")
        local.write_bytes(b"opaque checkpoint")


def test_the_listing_names_each_sealed_checkpoint_even_when_another_fails(tmp_path):
    (tmp_path / "out/2").mkdir(parents=True)
    (tmp_path / "out/2/checkpoint.bin").write_bytes(b"sealed earlier")
    available = {f"checkpoint/{index}/checkpoint.tar.gz" for index in (0, 1)}
    problems = execute.download_checkpoints(
        SealingPod(), [CAMPAIGN] * 3, MAIN_SHA, ENVIRON, available, tmp_path / "out", tmp_path
    )
    assert len(problems) == 1 and "checkpoint/0/" in problems[0]
    assert (tmp_path / "checkpoints.json").read_text() == "[1, 2]\n"
    assert sorted(path.name for path in (tmp_path / "out/1").iterdir()) == ["checkpoint.bin"]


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
        (300, None, 6, 2, None),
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
