"""An inference request from its first round to final acceptance, with the scripts the workflows call: a real git
repository, a GitHub kept in memory and simulated measurements."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SHEPHERD = ROOT / "harness/automations/shepherd"
sys.path.insert(0, str(SHEPHERD))

from mocks.inference_request import BRANCH, KERNEL, TARGET, Request, Run, git, schema
from scenarios.inference.acceptance import eligibility
from scenarios.inference.acceptance import final as acceptance
from scenarios.inference.acceptance.metrics import OFFICIAL
from scenarios.inference.workers import prepare
from scenarios.inference.workers.inference import round as inference_round
from scenarios.inference.workers.inference import worker as inference_worker
from scenarios.inference.workers.inference.round import InferenceRound
from scenarios.inference.workers.inference.worker import InferenceWorker
from scenarios.inference.workers.version import VERSION, Candidate, Version
from scenarios.inference.workers.workload import NotMeasuredError, NotServedError, VersionError, WorkloadError

INTERACTIVITY = "p90_full_response_intvty"
METRICS = ("tput_per_gpu", INTERACTIVITY, "p90_ttft_ms")


@pytest.fixture
def request_(tmp_path, monkeypatch):
    request = Request(tmp_path, monkeypatch)
    monkeypatch.setattr(prepare, "request_runs", lambda issue: request.runs)
    monkeypatch.setattr(prepare, "download_results", request.download_results)
    return request


def test_a_simulated_request_runs_from_the_baseline_to_final_acceptance(request_):
    first = request_.run(simulate={})
    assert (first["round"], first["total_gain"], first["trials"]) == (1, 0, [])
    base = git(request_.origin, "rev-parse", "main")
    assert git(request_.origin, "rev-parse", BRANCH) == base
    assert Path("traces/measured.json").is_file()
    assert "| baseline | - | the noise of Throughput per GPU is " in request_.report()

    # The batch is worse, so each is tested on its own.
    second = request_.run(simulate={"fast": 0.06, "slow": -0.09})
    assert [(trial["tested"], trial["kept"]) for trial in second["trials"]] == [
        (["fast", "slow"], False),
        (["fast"], True),
        (["slow"], False),
    ]
    assert second["total_gain"] == pytest.approx(0.06) and second["improved"]
    assert "fast" in " ".join(request_.files()) and "slow" not in " ".join(request_.files())
    report = request_.report()
    for text in ("+6.0%", "slow"):
        assert text in report

    third = request_.run(simulate={"small": 0.004})
    assert not third["improved"] and third["rounds_without_improvement"] == 1
    assert "small" in " ".join(request_.files())

    fourth = request_.run(simulate={"faster": 0.05, "unused": None})
    assert [trial["reason"] for trial in fourth["trials"] if trial["tested"] == ["unused"]] == [
        "AKLR did not serve it"
    ]
    assert fourth["total_gain"] == pytest.approx(1.06 * 1.004 * 1.05 - 1)
    assert fourth["rounds_without_improvement"] == 0
    assert "goal is reached" in request_.reason
    # The goal is reached, so nothing more has to be diagnosed.
    assert not Path("traces").exists()

    accepted = request_.run(mode="acceptance", simulate={})
    log = Path("results/progress.jsonl").read_text().splitlines()
    (columns,) = [event["columns"] for event in map(json.loads, log) if "columns" in event]
    assert columns.keys() == {"Round", "Total gain", "To the goal"} and columns["To the goal"] == "0.0%"
    assert request_.outcome == "success" and accepted["accuracy"] == "pass"
    assert accepted["total_gain"] == pytest.approx(fourth["total_gain"])
    assert git(request_.origin, "rev-list", "--count", f"main..{BRANCH}") == "3"
    assert git(request_.origin, "rev-parse", "main") == base


def test_a_round_after_a_missed_acceptance_starts_from_the_gain_that_was_accepted(request_):
    request_.run(simulate={})
    request_.run(simulate={"a": 0.11})
    assert "goal is reached" in request_.reason
    request_.run(mode="acceptance", simulate={})
    results = request_.runs[-1].artifacts["results"]
    missed = json.loads(results["e2e.json"])
    missed["details"] |= {"total_gain": 0.08, "total_gains": {"tput_per_gpu": 0.08}}
    results["e2e.json"] = json.dumps(missed)

    again = request_.run(simulate={})
    assert again["total_gain"] == pytest.approx(0.08) and request_.reason == "the next hotspots"
    assert Path("traces/measured.json").is_file() and request_.outcome == "success"
    after = request_.run(simulate={"b": 0.03})
    assert after["total_gain"] == pytest.approx(1.08 * 1.03 - 1) and "goal is reached" in request_.reason


def test_a_round_after_a_missed_acceptance_profiles_also_when_it_keeps_nothing(request_):
    request_.run(simulate={})
    request_.run(simulate={"a": 0.11})
    request_.run(mode="acceptance", simulate={})
    request_.run(simulate={"b": -0.05})
    assert Path("traces/measured.json").is_file()


def test_a_kept_kernel_is_taken_back_with_its_measurements(request_):
    request_.run(simulate={})
    request_.run(simulate={"wrong": 0.06, "right": 0.03})
    path = "aklr/plugins/simulated/impls/wrong.json"
    assert {path, f"measured/schemas/{path}"} <= set(request_.files())
    details = request_.run(remove=[path], simulate={})
    assert "wrong" not in " ".join(request_.files()) and "right" in " ".join(request_.files())
    (trial,) = details["trials"]
    assert trial["kept"] and trial["tested"] == [f"without {path}"]
    # A correction is no round without improvement.
    assert request_.outcome == "success" and details["rounds_without_improvement"] == 0


def test_a_file_that_the_request_changed_goes_back_to_what_it_was(request_):
    request_.run(simulate={})
    path = KERNEL.format("0")
    before = git(request_.origin, "show", f"{BRANCH}:{path}")
    request_.add_interface(path, schema(m=9))
    request_.run(remove=[path], simulate={})
    assert git(request_.origin, "show", f"{BRANCH}:{path}") == before
    with pytest.raises(SystemExit, match="did not change"):
        request_.prepare(remove=[path], simulate={})


def test_an_experiment_leaves_out_only_what_the_request_changed(request_):
    request_.run(simulate={})
    changed = KERNEL.format("1")
    request_.add_interface(changed, schema())
    request_.prepare(simulate={})
    target = {
        "id": "ask",
        "simulate": "success",
        "arms": [{"name": "as-is"}, {"name": "b", "remove": [changed]}],
    }

    def prepare_experiment():
        for directory in ("prepared", "version"):
            shutil.rmtree(directory)
        git(".", "worktree", "prune")
        Path("plan.json").write_text(json.dumps({"issue": "1", "targets": [target]}))
        prepare.main()

    prepare_experiment()
    target["arms"][1]["remove"] = [KERNEL.format("misspelled")]
    with pytest.raises(SystemExit, match="misspelled.json did not change"):
        prepare_experiment()


def test_a_kernel_that_is_taken_back_beats_no_new_one(request_):
    request_.run(simulate={})
    fast, new = KERNEL.format("fast"), KERNEL.format("new")
    request_.add_interface(fast, schema(1.5))
    request_.finish_kernels(5, {new: 1.2})
    rounds = request_.prepare(simulate={})["rounds"]
    candidate = Candidate(5, new)
    assert prepare.prepare_round({}, request_.runs, rounds) == ([], [candidate])
    assert prepare.prepare_round({"remove": [fast]}, request_.runs, rounds) == ([candidate], [])


def test_a_round_tests_only_the_kernels_that_it_names(request_):
    request_.run(simulate={})
    slow, fast = KERNEL.format("slow"), KERNEL.format("fast")
    request_.finish_kernels(5, {slow: 1.2, fast: 1.3})
    rounds = request_.prepare(simulate={})["rounds"]
    # Without names the faster one at the same Point leaves nothing to test of the other.
    assert prepare.prepare_round({}, request_.runs, rounds) == ([Candidate(5, fast)], [Candidate(5, slow)])
    assert prepare.prepare_round({"kernels": [slow]}, request_.runs, rounds) == ([Candidate(5, slow)], [])
    with pytest.raises(SystemExit, match="missing.json"):
        prepare.prepare_round({"kernels": [KERNEL.format("missing")]}, request_.runs, rounds)
    with pytest.raises(SystemExit, match="first round"):
        prepare.prepare_round({"kernels": [slow]}, request_.runs, [])


def test_an_experiment_gets_the_kernels_that_its_arms_name(request_):
    request_.run(simulate={})
    path = KERNEL.format("new")
    request_.finish_kernels(5, {path: 1.2})
    request_.finish_kernels(6, {path: 1.4})
    request_.prepare(simulate={})
    target = {"id": "ask", "simulate": "success", "arms": [{"name": "with", "kernels": [path]}]}

    def prepare_experiment():
        for directory in ("prepared", "version"):
            shutil.rmtree(directory)
        git(".", "worktree", "prune")
        Path("plan.json").write_text(json.dumps({"issue": "1", "targets": [target]}))
        prepare.main()
        return json.loads(Path("prepared/state.json").read_text())

    # The newest run that delivered it.
    assert prepare_experiment()["candidates"] == [{"run": 6, "path": path}]
    assert Candidate(6, path).file("kernels").is_file()
    target["arms"][0]["kernels"] = [KERNEL.format("missing")]
    with pytest.raises(SystemExit, match="missing.json"):
        prepare_experiment()


def test_a_request_keeps_its_load(request_):
    request_.run(simulate={})
    with pytest.raises(SystemExit, match="concurrency 48"):
        request_.prepare(concurrency=64, simulate={})


def test_the_acceptance_names_the_other_concurrencies_that_are_worse():
    def measured(gain, interactivity):
        gains = dict(zip(METRICS, (gain, interactivity, 0.0)))
        return {metric: {"gain": value, "noise": 0.01, "value": 1.0} for metric, value in gains.items()}

    class Workload:
        measure = staticmethod(lambda *_, **__: measured(0.12, 0.0))
        measure_everywhere = staticmethod(
            lambda *_: {"1": measured(0.05, 0.0), "48": measured(0.12, -0.05), "64": measured(0.1, -0.2)}
        )
        accuracy = staticmethod(lambda version: "pass")

    noise = dict.fromkeys(METRICS, 0.01)
    state = {"round": 3, "version": "1", "rounds": [{"commit": "0", "noise": noise}]}
    target = InferenceWorker.target_type.from_dict({**TARGET, "mode": "acceptance"})
    result = acceptance.Acceptance(target, state, Workload).run()
    # Only the goal's concurrency decides, by its repeated measurement.
    assert result.outcome == "success"
    assert result.reason == "accepted; worse at concurrency 64: p90_full_response_intvty"


@pytest.fixture
def accepted_request(request_):
    """A request whose final acceptance passed."""
    request_.run(simulate={})
    request_.run(simulate={"a": 0.11})
    request_.run(mode="acceptance", simulate={})
    assert request_.outcome == "success"
    return request_


def deliver(request_, remove="measured", **files):
    """What Shepherd leaves on the delivery's branch: the request's version on the newest main, and the files."""
    checkout = request_.directory / "delivery"
    subprocess.run(["git", "clone", "-q", request_.origin, checkout], check=True)
    git(checkout, "switch", "-qc", "shepherd/deliver-1")
    git(checkout, "merge", "-q", "--squash", f"origin/{BRANCH}")
    shutil.rmtree(checkout / remove)
    for path, text in files.items():
        (checkout / path).parent.mkdir(parents=True, exist_ok=True)
        (checkout / path).write_text(text)
    git(checkout, "add", ".")
    git(checkout, "commit", "-qm", "deliver")
    git(checkout, "push", "-qf", "origin", "HEAD")
    shutil.rmtree(checkout)
    return git(request_.origin, "rev-parse", "shepherd/deliver-1")


def add_to_main(request_):
    (request_.origin / "other.py").write_text("")
    git(request_.origin, "add", ".")
    git(request_.origin, "commit", "-qm", "main moves")
    return git(request_.origin, "rev-parse", "main")


def test_a_delivery_of_the_accepted_code_needs_no_new_measurement(accepted_request):
    commit = deliver(accepted_request)
    details = accepted_request.run(mode="delivery", simulate={})
    assert accepted_request.outcome == "success" and "accepted the same code" in accepted_request.reason
    assert details["version"] == commit and details["total_gain"] == pytest.approx(0.11)


def test_an_acceptance_under_other_limits_does_not_hold_for_a_delivery(accepted_request):
    deliver(accepted_request)
    limits = {INTERACTIVITY: {"loss": 0.05, "said": "5% less interactivity is fine"}}
    assert accepted_request.prepare(mode="delivery", limits=limits, simulate={})["accepted"] is None
    accepted_request.run(mode="acceptance", limits=limits, simulate={})
    limits[INTERACTIVITY]["said"] = "5% less"
    assert accepted_request.prepare(mode="delivery", limits=limits, simulate={})["accepted"]


def test_a_delivery_is_measured_against_the_main_it_is_based_on(accepted_request):
    main = add_to_main(accepted_request)
    commit = deliver(accepted_request)
    state = accepted_request.prepare(mode="delivery", simulate={})
    assert (state["baseline"], state["version"], state["accepted"]) == (main, commit, None)
    assert state["measured_from"] == git(accepted_request.origin, "rev-parse", BRANCH)


def test_the_accepted_code_is_not_delivered_on_an_older_main(accepted_request):
    deliver(accepted_request)
    add_to_main(accepted_request)
    with pytest.raises(SystemExit, match="newest main"):
        accepted_request.prepare(mode="delivery", simulate={})


def test_a_delivery_holds_neither_workflows_nor_measurements(accepted_request):
    with pytest.raises(SystemExit, match="no branch"):
        accepted_request.prepare(mode="delivery", simulate={})
    deliver(accepted_request, **{".github/workflows/x.yml": "on: push"})
    with pytest.raises(SystemExit, match=".github/workflows/x.yml"):
        accepted_request.prepare(mode="delivery", simulate={})
    # The measurements in main come from its CI alone.
    deliver(accepted_request, remove=".git/hooks")
    with pytest.raises(SystemExit, match="measured/"):
        accepted_request.prepare(mode="delivery", simulate={})
    # Any other file of the repository may be part of it.
    deliver(accepted_request, **{"aklr/core/x.py": "x = 1\n", "stack.json": "{}"})
    assert accepted_request.prepare(mode="delivery", simulate={})["accepted"] is None


def test_a_round_after_a_delivery_goes_on_from_the_gain_over_the_first_baseline(accepted_request):
    add_to_main(accepted_request)
    deliver(accepted_request)
    accepted_request.run(mode="delivery", simulate={})
    results = accepted_request.runs[-1].artifacts["results"]
    delivery = json.loads(results["e2e.json"])
    delivery["details"]["total_gain"] = 0.02
    results["e2e.json"] = json.dumps(delivery)
    assert accepted_request.prepare(simulate={})["total_gain"] == pytest.approx(0.11)


def test_a_delivery_needs_a_gain_but_not_the_goal():
    target = InferenceWorker.target_type.from_dict({**TARGET, "mode": "delivery"})
    noise = dict.fromkeys(METRICS, 0.01)
    state = {"round": 3, "rounds": [{"commit": "0", "noise": noise}], "accepted": None}
    state |= {"version": "2", "baseline": "1", "measured_from": "3"}
    for gain, outcome in ((0.05, "success"), (0.005, "unmet")):
        workload = Measurements(gain)
        workload.measure_everywhere = lambda *_: {}
        workload.accuracy = lambda version: "pass"
        assert acceptance.Acceptance(target, state, workload).run().outcome == outcome


def test_measurements_go_only_to_the_kernels_they_are_of(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    git(tmp_path, "init", "-q")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "2")
    for index, name in enumerate(("name", "email")):
        monkeypatch.setenv(f"GIT_CONFIG_KEY_{index}", f"user.{name}")
        monkeypatch.setenv(f"GIT_CONFIG_VALUE_{index}", "t")
    same, changed, gone = (KERNEL.format(name) for name in ("a1", "a2", "a3"))
    for path in (same, changed, gone):
        for file, text in ((Path(path), schema()), (Path("measured/schemas", path), schema(1.2))):
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(text)
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "measured")
    measured_from = git(tmp_path, "rev-parse", "HEAD")
    git(tmp_path, "rm", "-rq", "measured", gone)
    Path(changed).write_text(schema(m=2))
    git(tmp_path, "commit", "-qam", "main")
    checkout = tmp_path / "created"
    checkout.mkdir()
    file = Version("HEAD", measured_from=measured_from).create(checkout)
    measured = checkout / json.loads(file.read_text())["measured"]
    assert [str(path.relative_to(measured)) for path in measured.rglob("*.json")] == [same]


def test_two_rounds_in_a_row_without_improvement_ask_for_a_new_diagnosis(request_):
    request_.run(simulate={})
    request_.run(simulate={"a": 0.0})
    assert "next hotspots" in request_.reason
    last = request_.run(simulate={"b": -0.08})
    assert last["rounds_without_improvement"] == 2
    assert request_.reason == "diagnose again: 2 rounds in a row without improvement"
    # The version did not change, so there are no new traces.
    assert not Path("traces").exists()
    request_.run(mode="acceptance", simulate={})
    assert request_.outcome == "unmet"


def test_a_round_without_a_valid_measurement_is_no_round_without_improvement(request_):
    request_.run(simulate={})
    details = request_.run(simulate={"unused": None})
    assert details["improved"] is None and details["rounds_without_improvement"] == 0
    assert request_.outcome == "unmet"


def test_a_run_takes_every_kernel_that_was_never_tested(request_):
    fast, slow, new = (KERNEL.format(name) for name in ("a1", "a2", "a3"))
    request_.finish_kernels(1, {KERNEL.format("0"): 1.2}, measured_only=True)
    request_.run(simulate={})
    request_.finish_kernels(20, {fast: 1.4, slow: 1.3})
    request_.finish_kernels(21, {new: 1.5})
    every = [(1, KERNEL.format("0")), (20, fast), (20, slow), (21, new)]

    def untested(rounds):
        found = prepare.collect_candidates(request_.runs, rounds, {})
        return [(candidate.run, candidate.path) for candidate in found]

    assert untested([]) == every
    assert Candidate(21, new).file("measured").is_file()
    assert untested([{"candidates": [{"run": 20, "path": fast}]}]) == [every[0], *every[2:]]


def test_the_first_round_only_completes_the_measurements_of_the_baseline(request_):
    committed, new = KERNEL.format("0"), KERNEL.format("a1")
    request_.finish_kernels(1, {committed: 1.2}, measured_only=True)
    request_.finish_kernels(2, {new: 1.4})
    request_.prepare(simulate={})
    assert prepare.prepare_round({}, request_.runs, []) == ([Candidate(1, committed)], [])
    checkout = request_.directory / "first"
    checkout.mkdir()
    file = Version("HEAD").with_kernels([Candidate(1, committed)]).create(checkout)
    version = json.loads(file.read_text())
    assert (
        json.loads((checkout / version["measured"] / committed).read_text())["workloads"][0]["speedup"] == 1.2
    )
    assert "speedup" not in (checkout / version["checkout"] / committed).read_text()
    # A later round takes kernels only: measuring another committed one would move the baseline.
    shutil.rmtree("prepared/candidates")
    assert prepare.prepare_round({}, request_.runs, [{"candidates": []}]) == ([Candidate(2, new)], [])


def test_the_baseline_takes_no_measurement_of_another_kernel_than_its_own(request_):
    committed = KERNEL.format("0")
    measured = {"measured-schemas": {committed: schema(1.2, m=2)}}
    request_.runs.append(Run(1, measured))
    request_.prepare(simulate={})
    assert prepare.prepare_round({}, request_.runs, []) == ([], [Candidate(1, committed)])

    state = {
        "round": 1,
        "version": "0" * 40,
        "rounds": [],
        "total_gain": 0.0,
        "total_gains": {},
        "acceptance": None,
    }
    state |= {"candidates": [], "skipped": [{"run": 1, "path": committed}]}
    profiled = []

    class Workload:
        measure = staticmethod(
            lambda *_, **__: dict.fromkeys(METRICS, {"gain": None, "noise": 0.01, "value": 1})
        )
        export_schemas = staticmethod(lambda *_: {})
        profile = staticmethod(profiled.append)

    # Nothing is checked out here.
    request_.monkeypatch.setattr(Version, "create", lambda *_: None)
    request_.monkeypatch.setattr(inference_round, "save_patch", lambda *_, **__: None)
    result = InferenceRound(InferenceWorker.target_type.from_dict(TARGET), state, Workload).run()
    assert "differs" in result.details["trials"][0]["reason"]
    assert result.details["candidates"] == state["skipped"]
    assert result.outcome == "success" and profiled


def test_the_first_round_adds_the_schemas_that_the_workload_lacks(request_):
    path = "aklr/plugins/moe/impls/flydsl/moe_m768/0a.json"
    exports = []

    def export_schemas(self, version, language):
        exports.append(version)
        file = Path("version", path)
        file.parent.mkdir(parents=True)
        file.write_text("{}")
        return {path: [{"m": 768}]}

    request_.monkeypatch.setattr(inference_worker.SimulatedWorkload, "export_schemas", export_schemas)
    first = request_.run(simulate={})
    assert first["schemas"] == {path: [{"m": 768}]} and path in request_.files()
    assert request_.outcome == "success" and Path("traces/measured.json").is_file()
    # They are part of the baseline, so the next round has nothing else to measure than its kernel.
    second = request_.run(simulate={"a": 0.05})
    assert decided(second) == [(["a"], True)] and len(exports) == 1
    assert path in request_.files()


def test_no_baseline_is_measured_while_a_kernel_lacks_measurements(request_):
    def export_schemas(self, version, language):
        raise NotMeasuredError(["moe@1.0"])

    def measure(*_, **__):
        raise AssertionError("measured")

    request_.monkeypatch.setattr(inference_worker.SimulatedWorkload, "export_schemas", export_schemas)
    request_.monkeypatch.setattr(inference_worker.SimulatedWorkload, "measure", measure)
    request_.prepare(simulate={})
    assert InferenceWorker().main(["run"]) == 1
    result = json.loads(Path("results/e2e.json").read_text())
    assert result["reason"] == "kernels without measurements: moe@1.0"


def test_a_failed_export_keeps_the_baseline(request_):
    def export_schemas(self, version, language):
        raise WorkloadError("the server died")

    request_.monkeypatch.setattr(inference_worker.SimulatedWorkload, "export_schemas", export_schemas)
    details = request_.run(simulate={})
    assert details["schemas"] == {} and details["export_failure"] == "the server died"
    assert details["baseline"] and request_.outcome == "success"


def test_every_diagnosis_gets_what_the_baseline_measured(request_):
    baseline = request_.run(simulate={})["baseline"]
    # Without new kernels, as after a diagnosis that failed.
    request_.run(simulate={})
    assert json.loads(Path("traces/measured.json").read_text())["baseline"] == baseline


def test_every_diagnosis_gets_what_its_version_measured(request_):
    measure = inference_worker.SimulatedWorkload.measure

    def measure_values(self, previous, new=None, **options):
        measured = measure(self, previous, new, **options)
        gain = measured["tput_per_gpu"]["gain"] or 0
        return {metric: {**result, "value": 100 * (1 + gain)} for metric, result in measured.items()}

    request_.monkeypatch.setattr(inference_worker.SimulatedWorkload, "measure", measure_values)
    request_.run(simulate={})
    # The dropped kernel is measured last, and what it measured is not the version's.
    request_.run(simulate={"fast": 0.06, "slow": -0.09})
    metrics = json.loads(Path("traces/measured.json").read_text())["metrics"]
    assert metrics == dict.fromkeys(OFFICIAL, pytest.approx(106))
    # Nothing is measured without new kernels.
    request_.run(simulate={})
    assert json.loads(Path("traces/measured.json").read_text())["metrics"] == metrics


def test_the_dashboard_has_the_gain_of_a_round_that_reaches_the_goal(request_):
    request_.run(simulate={})
    request_.run(simulate={"fast": 0.11})
    reports = [json.loads(line) for line in Path("results/progress.jsonl").read_text().splitlines()]
    columns = [report["columns"] for report in reports if "columns" in report][-1]
    assert (columns["Total gain"], columns["To the goal"]) == ("+11.0%", "0.0%")


def interface_costs(request_, cost):
    """Every version with another commit than the one before it is slower by the cost."""
    measure = inference_worker.SimulatedWorkload.measure

    def measure_interface(self, previous, new=None, **options):
        measured = measure(self, previous, new, **options)
        if new and new.commit != previous.commit:
            measured["tput_per_gpu"]["gain"] -= cost
        return measured

    request_.monkeypatch.setattr(inference_worker.SimulatedWorkload, "measure", measure_interface)


def decided(details):
    return [(trial["tested"], trial["kept"]) for trial in details["trials"]]


def test_an_interface_that_costs_nothing_stays_and_is_no_round_without_improvement(request_):
    request_.run(simulate={})
    request_.add_interface("aklr/plugins/new/contract.py")
    details = request_.run(simulate={})
    assert decided(details) == [(["new interfaces"], True)]
    assert details["improved"] is None and details["rounds_without_improvement"] == 0
    assert request_.outcome == "success" and Path("traces/measured.json").is_file()
    assert "aklr/plugins/new/contract.py" in request_.files()
    # It was measured once.
    assert decided(request_.run(simulate={"a": 0.05})) == [(["a"], True)]


def test_an_interface_that_costs_time_leaves_the_version_with_its_kernels(request_):
    request_.run(simulate={})
    kernel = "aklr/plugins/new/impls/flydsl/k/1.json"
    request_.add_interface("aklr/plugins/new/contract.py")
    interface_costs(request_, 0.05)
    create = prepare.create_candidates

    def create_with_its_kernel(target, run_id):
        return [*create(target, run_id), Candidate(run_id, kernel)]

    request_.monkeypatch.setattr(prepare, "create_candidates", create_with_its_kernel)
    details = request_.run(simulate={"a": 0.06})
    assert decided(details) == [
        (["new interfaces"], False),
        (["flydsl/k/1"], False),
        (["a"], True),
    ]
    assert "worse beyond the noise" in details["trials"][0]["reason"]
    assert details["total_gain"] == pytest.approx(0.06)
    files = request_.files()
    assert "aklr/plugins/new/contract.py" not in files and any("a.json" in file for file in files)


def test_a_kernel_that_another_one_beats_at_every_point_is_not_tested():
    candidates = [Candidate(1, "a.json"), Candidate(2, "b.json"), Candidate(3, "c.json")]
    schemas = {
        candidates[0]: json.loads(schema(1.2)),
        candidates[1]: json.loads(schema(1.5)),
        candidates[2]: json.loads(schema(1.1, m=8)),
    }
    assert eligibility.find_beaten(schemas, []) == [candidates[0]]
    assert eligibility.find_beaten(schemas, [json.loads(schema(2.0))]) == candidates[:2]
    # Of two equal ones the later is kept.
    schemas[candidates[0]] = schemas[candidates[1]]
    assert eligibility.find_beaten(schemas, []) == [candidates[0]]


class Measurements:
    """Answers each comparison with the next of the given gains, or raises it."""

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def measure(self, previous, new=None, *, confirm=(), repeats=1):
        self.calls.append(([candidate.path for candidate in confirm], repeats))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        gains = dict(zip(METRICS, (answer, 0.0, 0.0)))
        if isinstance(answer, dict):
            gains = {**gains, "tput_per_gpu": 0.05, **answer}
        return {metric: {"gain": gain, "noise": None, "value": 1.0} for metric, gain in gains.items()}


def run_round(answers, *candidates, **fields):
    noise = dict.fromkeys(METRICS, 0.01)
    state = {
        "round": 2,
        "version": "0" * 40,
        "rounds": [
            {
                "noise": noise,
                "gain": 0.0,
                "improved": None,
                "rounds_without_improvement": 0,
                "commit": "0" * 40,
            }
        ],
        "total_gain": 0.0,
        "total_gains": {},
        "acceptance": None,
        "candidates": [],
        "skipped": [],
    }
    target = InferenceWorker.target_type.from_dict({**TARGET, **fields})
    tested = InferenceRound(target, state, Measurements(*answers))
    tested.test_kernels([Candidate(1, path) for path in candidates])
    return tested


@pytest.mark.parametrize(
    "answers, kept, gain",
    [
        ([0.05, 0.04], True, 0.04),
        ([0.05, 0.0], False, 0),
        ([0.005], False, 0),
        ([VersionError("no")], False, 0),
    ],
)
def test_a_setting_is_kept_only_when_it_is_better_twice(answers, kept, gain):
    setting = {"env": {"A": "1"}}
    tested = run_round(answers)
    tested.target = InferenceWorker.target_type.from_dict({**TARGET, "settings": [setting]})
    tested.test_settings()
    assert decisions(tested) == [(["A=1"], kept)] and tested.gain == pytest.approx(gain)
    assert tested.current.settings == (setting if kept else {}) and len(tested.workload.calls) == len(answers)


def decisions(tested):
    return [(trial["tested"], trial["kept"]) for trial in tested.trials]


@pytest.mark.parametrize("taken_back, new, improved", [(-0.05, 0.03, True), (0.05, -0.03, False)])
def test_what_is_taken_back_does_not_say_whether_the_new_kernels_helped(taken_back, new, improved):
    tested = run_round([taken_back, new])
    path = KERNEL.format("old")
    tested.target = InferenceWorker.target_type.from_dict({**TARGET, "remove": [path]})
    tested.take_back()
    tested.test_kernels([Candidate(1, "new")])
    details = tested._summarize()
    assert details["improved"] is improved
    assert details["rounds_without_improvement"] == (0 if improved else 1)
    # The total has both.
    kept = (1 + taken_back) * (1 + new if improved else 1) - 1
    assert details["total_gain"] == pytest.approx(kept)


def test_one_pair_decides_unless_it_is_close_to_the_noise():
    clear = run_round([0.05], "a", "b")
    assert clear.workload.calls == [(["a", "b"], 1)] and decisions(clear) == [(["a", "b"], True)]
    close = run_round([0.015, 0.03], "a")
    # The kernel was already seen to be served.
    assert close.workload.calls == [(["a"], 1), ([], 2)] and close.gain == pytest.approx(0.03)


def limited(**limits):
    return {"limits": {name: {**limit, "said": "ann"} for name, limit in limits.items()}}


def test_a_better_version_that_costs_an_official_metric_waits_for_the_user():
    tested = run_round([{INTERACTIVITY: -0.05}], "a")
    (trial,) = tested.trials
    assert not trial["kept"] and trial["trade_offs"] == [INTERACTIVITY] and "for the user" in trial["reason"]
    # One that gains nothing for it is no choice.
    (trial,) = run_round([{"tput_per_gpu": 0.0, INTERACTIVITY: -0.05}] * 2, "a").trials
    assert not trial["kept"] and trial["trade_offs"] == [] and "worse beyond the noise" in trial["reason"]


def test_another_metric_is_reported_and_does_not_decide():
    (trial,) = run_round([{"p90_ttft_ms": -0.05}], "a").trials
    assert trial["kept"] and trial["also_worse"] == {"p90_ttft_ms": -0.05}


@pytest.mark.parametrize(
    "limits, kept",
    [
        ({INTERACTIVITY: {"loss": 0.1}}, True),
        ({INTERACTIVITY: {"loss": 0.02}}, False),
        ({INTERACTIVITY: {"loss": 0.1}, "p90_ttft_ms": {"loss": 0}}, False),
        # Every measurement has the value 1.
        ({INTERACTIVITY: {"value": 0.9}, "p90_ttft_ms": {"value": 2}}, True),
        ({INTERACTIVITY: {"value": 1.1}}, False),
        ({INTERACTIVITY: {"loss": 0.1}, "p90_ttft_ms": {"value": 0.5}}, False),
    ],
)
def test_a_limit_of_the_user_decides_a_trade_off(limits, kept):
    answer = {INTERACTIVITY: -0.05, "p90_ttft_ms": -0.03}
    (trial,) = run_round([answer], "a", **limited(**limits)).trials
    assert trial["kept"] is kept and trial["trade_offs"] == []
    assert kept or "breaks the limit" in trial["reason"]


def test_a_limit_counts_every_loss_since_the_baseline():
    limits = limited(**{INTERACTIVITY: {"loss": 0.05}})
    tested = run_round([{INTERACTIVITY: -0.04}] * 2, "a", **limits)
    tested.test_kernels([Candidate(1, "b")])
    assert decisions(tested) == [(["a"], True), (["b"], False)]


def test_a_trade_off_is_tested_again_once_the_user_set_a_limit(request_):
    candidate = Candidate(1, KERNEL.format("0"))
    trial = {"tested": [candidate.name], "kept": False, "trade_offs": [INTERACTIVITY]}
    rounds = [{"candidates": [vars(candidate)], "trials": [trial]}]
    assert eligibility.find_decided(rounds, {}) == [candidate]
    assert eligibility.find_decided(rounds, {"p90_ttft_ms": {}}) == [candidate]
    assert eligibility.find_decided(rounds, {INTERACTIVITY: {}}) == []
    # A later round has decided.
    rounds.append({"candidates": [vars(candidate)], "trials": [{**trial, "trade_offs": []}]})
    assert eligibility.find_decided(rounds, {INTERACTIVITY: {}}) == [candidate]


def test_a_request_keeps_its_goal_and_what_its_baseline_measured(request_):
    request_.run(simulate={})
    with pytest.raises(SystemExit, match="metric tput_per_gpu"):
        request_.prepare(metric="p90_ttft_ms", simulate={})
    with pytest.raises(SystemExit, match="did not measure p99_ttft_ms"):
        request_.prepare(simulate={}, **limited(p99_ttft_ms={"loss": 0}))


def test_a_latency_that_falls_twice_falls_by_less_than_the_sum(request_):
    request_.run(simulate={}, metric="p90_ttft_ms")
    request_.run(simulate={"a": 0.1}, metric="p90_ttft_ms", goal=0.5)
    total = request_.run(simulate={"b": 0.1}, metric="p90_ttft_ms", goal=0.5)["total_gain"]
    assert total == pytest.approx(0.19)


def test_kernels_that_are_only_worse_together_keep_the_ones_that_fit():
    # b is measured on top of a.
    tested = run_round([-0.05, 0.05, -0.04], "a", "b")
    assert decisions(tested) == [(["a", "b"], False), (["a"], True), (["b"], False)]


def test_small_losses_do_not_add_up_to_a_refused_one():
    tested = run_round([-0.05, -0.004, -0.004, 0.004, 0.004], "a", "b")
    assert decisions(tested) == [(["a", "b"], False), (["a"], False), (["b"], True)]


def test_a_worse_kernel_does_not_hide_behind_a_better_one():
    # 0.007 is within the noise, so the pair is measured again before each kernel is measured alone.
    tested = run_round([0.007, 0.007, 0.06, -0.05], "a", "b")
    assert decisions(tested) == [(["a", "b"], False), (["a"], True), (["b"], False)]
    assert tested.gain == pytest.approx(0.06)


def test_a_kernel_that_is_not_served_or_breaks_the_server_leaves_the_others():
    failed = VersionError("no")
    tested = run_round([NotServedError(["a"]), failed, 0.05, failed, failed], "a", "b", "c")
    assert decisions(tested) == [(["a"], False), (["b", "c"], False), (["b"], True), (["c"], False)]


def test_a_single_kernel_that_does_not_run_is_measured_once_more():
    tested = run_round([VersionError("no"), 0.05], "a")
    assert decisions(tested) == [(["a"], True)] and len(tested.workload.calls) == 2


def test_a_failure_of_the_machine_is_no_verdict_on_the_kernels():
    with pytest.raises(WorkloadError):
        run_round([WorkloadError("the client failed")], "a")


def test_the_commit_changes_nothing_when_it_is_repeated_and_never_forces(request_):
    request_.run(simulate={})
    request_.run(simulate={"a": 0.05})
    tip = git(request_.origin, "rev-parse", BRANCH)
    assert request_.commit().returncode == 0
    assert git(request_.origin, "rev-parse", BRANCH) == tip
    assert json.loads(Path("round.json").read_text())["commit"] == tip


def test_the_commit_keeps_what_another_worker_added_meanwhile(request_):
    request_.run(simulate={})
    request_.prepare(simulate={"a": 0.05})
    assert InferenceWorker().main(["run"]) == 0
    request_.add_interface("aklr/plugins/new/contract.py")
    assert request_.commit().returncode == 0
    files = request_.files()
    assert "aklr/plugins/new/contract.py" in files and any("a.json" in file for file in files)
    # The record names what was measured, so that the next round measures the rest.
    measured = json.loads(Path("round.json").read_text())["commit"]
    assert "contract.py" not in git(request_.origin, "ls-tree", "-r", "--name-only", measured)
    tip = git(request_.origin, "rev-parse", BRANCH)
    assert request_.commit().returncode == 0
    assert json.loads(Path("round.json").read_text())["commit"] == measured
    assert git(request_.origin, "rev-parse", BRANCH) == tip


def test_ops_that_were_added_at_once_keep_their_points_in_the_shared_list(request_):
    def list_points(*ops):
        entries = [f'    Point(\n        op="{op}",\n        axes=4,\n    ),\n' for op in ops]
        return f"POINTS = (\n{''.join(entries)})\n"

    cases = "tests/plugins/sglang/cases.py"
    request_.run(simulate={})
    request_.add_interface(cases, list_points("old"))
    request_.prepare(simulate={"a": 0.05})
    assert InferenceWorker().main(["run"]) == 0
    (VERSION / cases).write_text(list_points("old", "mine"))
    with open("results/files/e2e/commit.patch", "a") as patch:
        patch.write(git(VERSION, "diff", "--", cases) + "\n")
    request_.add_interface(cases, list_points("old", "theirs"))
    done = request_.commit()
    assert done.returncode == 0, done.stderr
    merged = git(request_.origin, "show", f"{BRANCH}:{cases}") + "\n"
    assert merged in (list_points("old", "mine", "theirs"), list_points("old", "theirs", "mine"))


def test_a_change_that_conflicts_with_another_worker_is_not_committed(request_):
    request_.run(simulate={})
    request_.prepare(simulate={"a": 0.05})
    assert InferenceWorker().main(["run"]) == 0
    kernel = next(Path("prepared/candidates").rglob("kernels/**/a.json"))
    request_.add_interface(str(kernel).split("/kernels/")[1])
    tip = git(request_.origin, "rev-parse", BRANCH)
    assert request_.commit().returncode != 0
    assert git(request_.origin, "rev-parse", BRANCH) == tip


def test_a_version_is_checked_out_again_after_its_directory_was_removed(request_):
    request_.prepare(simulate={})
    Path("noop.py").touch()
    request_.monkeypatch.setenv("HOME", str(request_.directory))
    script = SHEPHERD / "scenarios/inference/workers/run_on_version.sh"
    shutil.rmtree("version")
    done = subprocess.run(["bash", script, "noop.py", "HEAD"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert Path("version/.git").exists()


def write_change(path):
    Path("results/files/e2e/commit.patch").write_text(
        f"diff --git a/{path} b/{path}\nnew file mode 100644\n--- /dev/null\n+++ b/{path}\n@@ -0,0 +1 @@\n+x\n"
    )


@pytest.mark.parametrize("path", [".github/workflows/x.yml", "tests/plugins/../../x"])
def test_the_commit_refuses_changes_of_the_workflows(request_, path):
    request_.run(simulate={})
    request_.prepare(simulate={"a": 0.05})
    assert InferenceWorker().main(["run"]) == 0
    write_change(path)
    tip = git(request_.origin, "rev-parse", BRANCH)
    assert request_.commit().returncode != 0
    assert git(request_.origin, "rev-parse", BRANCH) == tip


def test_the_commit_takes_a_change_anywhere_else_in_the_repository(request_):
    request_.run(simulate={})
    request_.prepare(simulate={"a": 0.05})
    assert InferenceWorker().main(["run"]) == 0
    write_change("aklr/core/x.py")
    assert request_.commit().returncode == 0
    assert git(request_.origin, "show", f"{BRANCH}:aklr/core/x.py") == "x"
