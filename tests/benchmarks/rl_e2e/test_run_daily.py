# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""run_daily.py: the daily job end to end, planned first, on fakes/ (an SGLang server that sleeps and a Miles runner
that only writes a log), what the site shows of it, and how a run's verdict follows from its parts."""

import contextlib
import json
import shutil
import socket
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from rl_e2e import plan, publish, report, run_daily
from rl_e2e.gates import pair_verdict, sweep_verdict
from rl_e2e.gates.engine_log import RECIPE
from rl_e2e.runners import rollout_sweep

from tests.benchmarks.rl_e2e import engine_lines
from tests.benchmarks.rl_e2e.git_repo import commit

FAKES = Path(__file__).resolve().parent / "fakes"
CARDS = 4
CHECKOUT = {RECIPE: engine_lines.recipe(), engine_lines.SCHEMA: engine_lines.schema()}
# the sweep's protocol in tenths of a second a server; no window is too short for a loaded machine
SHORT = "--tokenizer none --n1 9 --n2 99 --decode-bs 4 --ctx-tokens 64 --prefill p:2048:8 --min-window-s 0"
SCHEDULED = {"run_id": "42", "run_url": "https://run", "commit": "c" * 40, "ref": "main", "event": "schedule"}


def quiet_calibration() -> dict:
    """The short protocol's calibration, with a noise no timing of a loaded machine reaches: the fakes are equally
    fast, and the sweep must not say otherwise."""
    given = "--model-path m --work-dir w --out o --rounds 1 --arm off:off"
    protocol = rollout_sweep.protocol_of(rollout_sweep.build_parser().parse_args(f"{given} {SHORT}".split()))
    _, corpus = rollout_sweep.build_corpus(None, protocol)
    points = {name: {"sigma_pair_pct": 50.0} for name in sweep_verdict.point_names(protocol)}
    return {"protocol_id": sweep_verdict.protocol_id(protocol, corpus), "floor_pct": 0.5, "points": points}


@pytest.fixture(scope="module")
def port():
    """The first of ten ports that no other run of the tests on this machine takes: the last of them is held."""
    with socket.socket() as held:
        for first in range(20000, 30000, 10):
            with contextlib.suppress(OSError):
                held.bind(("127.0.0.1", first + 9))
                break
        yield first


def daily_job(
    tmp_path: Path,
    patch: pytest.MonkeyPatch,
    port: int,
    lines: list[str],
    checkout: dict = CHECKOUT,
    *flags: str,
) -> SimpleNamespace:
    """The committed recipe's daily job on the fakes, its AKLR-on engines logging `lines`."""
    out, sweep_command = tmp_path / "out", run_daily.sweep_command
    (tmp_path / "miles_runner.sh").write_text(f"exec python3 {FAKES / 'miles_runner.py'}\n")
    (tmp_path / "on.log").write_text("\n".join(lines) + "\n")
    (tmp_path / "jit").mkdir()
    patch.setattr(run_daily, "MILES_RUNNER", tmp_path / "miles_runner.sh")
    patch.setattr(run_daily, "sweep_command", lambda *args: [*sweep_command(*args), *SHORT.split()])
    patch.setattr(run_daily, "PORT_BASE", port)
    patch.setattr(run_daily, "CARDS", CARDS)
    patch.setattr(run_daily.signal, "signal", lambda *_: None)  # pytest keeps its own handlers
    patch.setenv("PYTHONPATH", str(FAKES))
    patch.setenv("RL_BENCH_SERVER_POLL_S", "0.05")
    patch.setenv("AKLR_STRAY", "1")  # the caller's own AKLR settings reach neither arm
    patch.setenv("FAKE_ON_LINES", str(tmp_path / "on.log"))
    tested = commit(tmp_path / "aklr", checkout)
    assert plan.main(["--commit", tested, "--aiter-sha", "a" * 40, "--out", str(tmp_path / "plan")]) == 0
    (file,) = (tmp_path / "plan").rglob("plan.json")
    made = json.loads(file.read_text())
    made["recipe"]["sweep_calibration"] = quiet_calibration()
    file.write_text(json.dumps(made))
    argv = ["--plan", str(file), "--out", str(out), "--local", str(tmp_path / "local"), "--site", "/site"]
    argv += ["--aklr-root", str(tmp_path / "aklr"), "--aiter-jit-dir", str(tmp_path / "jit")]
    code = run_daily.main([*argv, *flags])
    summary = json.loads((out / "daily_summary.json").read_text())
    return SimpleNamespace(code=code, summary=summary, root=tmp_path, out=out, plan=file, made=made)


def site_of(run: SimpleNamespace, tmp_path: Path, **changed) -> Path:
    """The run's report site, as the workflow's report job makes it, with fields of its summary changed."""
    results = shutil.copytree(run.out, tmp_path / "results" / report.RESULTS_DIR.format(engine_lines.MODEL))
    (results / "daily_summary.json").write_text(json.dumps(run.summary | changed))
    report.build(run.root / "plan" / "manifest.json", tmp_path / "results", tmp_path / "site", "https://run")
    return tmp_path / "site"


@pytest.fixture(scope="module")
def green(tmp_path_factory, port):
    with pytest.MonkeyPatch.context() as patch:
        yield daily_job(tmp_path_factory.mktemp("green"), patch, port, engine_lines.on(26))


def test_a_daily_run_that_holds_is_green(green):
    summary = green.summary
    assert (green.code, summary["verdict"], summary["reasons"]) == (0, "PASS", [])
    parts = [json.loads((green.out / "sweep" / f"gpu{card}.json").read_text()) for card in range(CARDS)]
    assert [part["asked"] for part in parts] == [[card] for card in range(CARDS)]
    # each arm is started first on as many cards as the other
    assert sum(part["rounds"][0]["launches"][0]["arm"] == "off" for part in parts) == CARDS / 2
    pair = summary["stages"]["e2e"]["verdict"]
    assert pair["steady"]["on"]["tok_per_gpu_s"] == 1280.0
    assert pair["checks"]["convergence_screen"]["metrics"]["abs_diff"]["on"] == 0.007
    assert pair["checks"]["rollout_memory"]["on"] == 200.0
    assert summary["contracts"][0]["kernels"] == [engine_lines.KERNEL]


def test_the_two_arms_differ_in_aklr_alone(green):
    off, on = (json.loads((green.out / f"env_aklr_{arm}.json").read_text()) for arm in ("off", "on"))
    differing = {name for name in off.keys() | on.keys() if off.get(name) != on.get(name)} - {"_"}
    of_aklr = {"AKLR_ENABLE", "AKLR_SRC", "AKLR_TRACE", "AKLR_AITER_PLUGIN"}
    assert differing == of_aklr | {"RUN_NAME", "RL_EVAL_SCORES_FILE"}
    assert "AKLR_STRAY" not in off.keys() | on.keys()
    # the recipe's arguments, then the run's own
    assert "--rollout-shuffle --" in off["MILES_ARGS"] and "--lr 1e-06 --" in off["MILES_ARGS"]
    assert "--eval-interval 25 --" in off["MILES_ARGS"] and "--check-weight-update-equal" in off["MILES_ARGS"]


def test_a_green_run_is_published_under_its_run_key_without_where_it_ran(green, tmp_path):
    places = f"{green.out}/a {green.root}/local/b {green.root}/aklr/c 10.0.0.1"
    site = site_of(green, tmp_path, reasons=[places])
    (group,) = publish.merge(site, tmp_path / "rl", SCHEDULED)["groups"].values()
    assert (group["run_key"], group["complete"], group["status"]) == (green.made["run_key"], True, "ok")
    assert (group["tok_off"], group["tok_ratio"]) == (1280.0, 1.0)
    assert group["last_green"] == green.made["aklr_sha"]
    published = "".join(path.read_text() for path in (tmp_path / "rl").rglob("*") if path.is_file())
    assert engine_lines.KERNEL in published and "<results>/a <node-local>/b <aklr>/c <ip>" in published
    assert str(green.root) not in published


def test_a_run_that_served_nothing_keeps_the_published_numbers_and_a_red_one_replaces_them(green, tmp_path):
    section, green_sha, red_sha = tmp_path / "rl", green.made["aklr_sha"], "d" * 40

    def published(run_id: str, **changed) -> dict:
        source = SCHEDULED | {"run_id": run_id, "commit": run_id * 40}
        site = site_of(green, tmp_path / run_id, **changed)
        (group,) = publish.merge(site, section, source, descends=lambda *_: False)["groups"].values()
        return group

    published("1")
    kept = published("2", verdict="INVALID_NO_TARGET_SERVED")
    assert (kept["status"], kept["tok_ratio"], kept["last_attempt"]["status"]) == ("ok", 1.0, "not-served")
    red = published("3", verdict="FAIL", aklr_sha=red_sha)
    assert (red["status"], red["aklr_sha"], red["last_green"]) == ("failed", red_sha, green_sha)
    assert red["complete"]  # nothing is won by measuring it again
    assert publish.rerender_main([str(section)]) == 0
    (group,) = json.loads((section / "latest.json").read_text())["groups"].values()
    assert group["last_green"] == green_sha
    assert sorted(path.name for path in (section / "history").iterdir()) == ["1", "2"]


@pytest.mark.parametrize(
    ("changed", "said"),
    [({"run_key": "0" * 64}, "another run key"), ({"verdict": "RUNNING"}, "ended before its verdict")],
)
def test_results_of_another_plan_or_without_a_verdict_are_not_shown(green, tmp_path, changed, said):
    site = site_of(green, tmp_path, **changed)
    (row,) = json.loads((site / "manifest.json").read_text())["groups"]
    assert (row["status"], row["complete"], row["report"]) == ("failed", False, False)
    assert said in row["error"]


def test_a_run_by_hand_is_not_published(tmp_path):
    with pytest.raises(run_daily.ConfigError, match="only a scheduled run is published"):
        publish.merge(tmp_path, tmp_path / "rl", SCHEDULED | {"event": "workflow_dispatch"})


def test_a_checkout_of_another_commit_than_the_plans_is_refused(green, tmp_path):
    commit(tmp_path, CHECKOUT, "another")
    with pytest.raises(run_daily.ConfigError, match="--plan measures"):
        run_daily.job_of(SimpleNamespace(plan=green.plan, aklr_root=str(tmp_path)))


def test_a_run_that_breaks_its_mechanisms_is_red_and_leaves_a_ticket(tmp_path, monkeypatch, port):
    started = run_daily.sweep_command
    monkeypatch.setattr(run_daily, "sweep_command", lambda *job: ["false"] if job[1] == 3 else started(*job))
    monkeypatch.setenv("FAKE_RIGHT_ON", "60")
    block = engine_lines.dispatched(501, 1, contract="qwen2_moe_mxfp4_moe@1.0")
    # served from a validation run: the commit's own schema has no measurement
    measured, unmeasured = tmp_path / "measured", CHECKOUT | {engine_lines.SCHEMA: engine_lines.schema(None)}
    (measured / engine_lines.SCHEMA).parent.mkdir(parents=True)
    (measured / engine_lines.SCHEMA).write_text(engine_lines.schema())
    lines, flags = [*engine_lines.on(25), block], ("--measured-dir", str(measured))
    run = daily_job(tmp_path, monkeypatch, port, lines, unmeasured, *flags)
    assert (run.code, run.summary["verdict"]) == (1, "FAIL")
    failed = run.summary["stages"]["e2e"]["verdict"]["failed_checks"]
    assert failed == ["weight_epochs", "routing_replay_guard", "final_eval"]
    assert "rounds [3] were asked for" in run.summary["reasons"][0]
    ticket = (run.out / "triage_ticket.md").read_text()
    assert "Lifecycle: the scheduler 501 logged the weight epochs" in ticket
    assert "Expected operator: qwen2_moe_mxfp4_moe@1.0" in ticket  # and not that nothing qualifies
    given = json.loads((run.out / "env_aklr_on.json").read_text())["AKLR_MEASURED_DIR"]
    swept = json.loads((run.out / "sweep" / "gpu0.json").read_text())["arms"]["on"]["measured_dir"]
    assert given == swept == str(measured)
    (page,) = site_of(run, tmp_path).rglob("sglang/index.html")
    assert "kernels as a validation run measured them" in page.read_text()


# ------------------------------------------------------------------ the verdict


@pytest.mark.parametrize(
    ("verdict", "state"),
    [("INCONCLUSIVE", "PASS"), ("REGRESSION", "FAIL"), ("INVALID", "FAIL")],
)
def test_a_sweep_that_regressed_or_is_no_measurement_fails(monkeypatch, verdict, state):
    judged = {"state": verdict, "problems": [], "points": {}}
    monkeypatch.setattr(sweep_verdict, "judge", lambda *_, **__: judged)
    assert run_daily.sweep_stage({}, {}, 3)["state"] == state
    assert run_daily.sweep_stage(None, {}, 3)["state"] == "FAIL"  # no card left a file


@pytest.mark.parametrize(
    ("sweep", "e2e", "served", "verdict"),
    [
        ("PASS", "PASS", "SERVED", "PASS"),
        ("PASS", "PASS", "PARTIAL", "PASS"),
        ("FAIL", "PASS", "SERVED", "FAIL"),
        ("PASS", "FAIL", "NO_TARGET_SERVED", "INVALID_NO_TARGET_SERVED"),
        ("PASS", "PASS", "UNREGISTERED_SERVED", "FAIL"),
        ("PASS", "PASS", "NOTHING_QUALIFIED", "FAIL"),
        ("PASS", "INCOMPLETE", "SERVED", "INCOMPLETE"),
        ("PASS", "PASS", "NOT_JUDGED", "INCOMPLETE"),
    ],
)
def test_the_worst_part_decides_the_run(sweep, e2e, served, verdict):
    stages = {"sweep": {"state": sweep, "why": ""}, "e2e": {"state": e2e, "why": ""}}
    assert run_daily.decide(stages, {"state": served, "problems": ["why"]})[0] == verdict


@pytest.mark.parametrize(
    ("judged", "code", "told", "state"),
    [
        ("PASS", 0, False, "PASS"),
        ("INSUFFICIENT_STEADY_STEPS", 0, False, "INCOMPLETE"),
        ("FAIL", -15, True, "INCOMPLETE"),
        ("FAIL", 143, True, "INCOMPLETE"),
        ("FAIL", -15, False, "FAIL"),  # a kill that nobody accounts for
        ("FAIL", -11, True, "FAIL"),
    ],
)
def test_a_pair_that_was_cut_or_has_too_few_steady_steps_is_incomplete(
    monkeypatch, green, judged, code, told, state
):
    verdict, recipe = {"state": judged, "failed_checks": []}, green.made["recipe"]["daily"]["e2e"]
    monkeypatch.setattr(pair_verdict, "judge", lambda *_, **__: verdict)
    stage = run_daily.e2e_stage({"off": {"rc": 0}, "on": {"rc": code}}, recipe, told_to_stop=told)
    assert (stage["state"], stage["verdict"]) == (state, verdict)  # what is known of a cut pair is shown


def test_a_job_told_to_stop_during_the_first_arm_does_not_start_the_second(tmp_path, monkeypatch, green):
    told = threading.Event()
    monkeypatch.setattr(run_daily, "run_arm", lambda *_: told.set() or 143)
    job = SimpleNamespace(out=tmp_path, local=tmp_path, recipe=green.made["recipe"])
    arms = run_daily.run_pair(job, told)
    assert list(arms) == ["off"]
    assert run_daily.e2e_stage(arms, {}, told_to_stop=True)["state"] == "INCOMPLETE"
