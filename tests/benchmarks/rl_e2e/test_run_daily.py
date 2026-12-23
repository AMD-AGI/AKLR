# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""run_daily.py: the daily job end to end, planned first, on fakes/ (an SGLang server that sleeps and a Miles runner
that only writes a log), what report.py publishes of it, and how a run's verdict follows from its parts."""

import json
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest
from rl_e2e import plan, report, run_daily
from rl_e2e.gates import verify_bench_contract, verify_target_served

FAKES = Path(__file__).resolve().parent / "fakes"
MODEL, SHA, AITER = "qwen35-35b-a3b", "c" * 40, "a" * 40
NODE = "mi355x-whitelist-123"
SCHEMA = "aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n2048_k4096/87d35e92dce4692c.json"
KERNEL = {
    "language": "flydsl",
    "entry_point": "gemm",
    "sources": [{"path": "gemm.py", "content": "def gemm(): pass"}],
}
SERVED_BY = f"flydsl:gemm_n2048_k4096:{verify_bench_contract.kernel_hash(KERNEL)[:12]}"
REGISTERED = [{"schema": SCHEMA, "workloads": ["m=1", "m=2", "m=4", "m=8"]}]
PIDS, ROWS = (501, 502, 503, 504), (1, 2, 4, 8)
ALL = dict.fromkeys(PIDS, ROWS)  # every scheduler serves the GEMM at every registered row count
# the sweep's protocol in tenths of a second a server
SHORT = ["--tokenizer", "none", "--n1", "20", "--n2", "120", "--decode-bs", "4,1", "--ctx-tokens", "64",
         "--prefill", "prefill_s:2048:8", "--min-window-s", "0.04"]  # fmt: skip


def engine_log(served: dict[int, tuple[int, ...]], *, epochs: int = 26, more: str = "") -> str:
    """What four engines' schedulers log: AITER asks AKLR, the hooks, the GEMMs served, the weight epochs."""
    lines = [more]
    for pid in PIDS:
        lines += [f"aklr aiter_provider status; role=scheduler pid={pid} aiter_plugin=1 enabled=aklr asks_aklr=true "
                  "kill_switch=false config_source=api eligible_ops=gemm_a16w16:1",
                  f"(CommandActor pid={pid}) aklr hooks 9 sglang functions on sglang 1.0.1",
                  f"aklr applied 9/9 sglang hooks on sglang 1.0.1; role=scheduler pid={pid} "
                  f"targets=sglang.x.init,{','.join(verify_target_served.REQUIRED_ROUTES)}",
                  f"[aklr plugin] pid={pid} framework=sglang target=sglang.x.forward route=aklr.x result=fallback reason=no_workload"]  # fmt: skip
        gemm = f"[aklr op] pid={pid} contract=gemm@1.0 scenario=gemm_n2048_k4096 point=m={{}},n=2048,k=4096 result="
        lines += [f"{gemm.format(m)}served kernel={SERVED_BY} reason=-" for m in served.get(pid, ())]
        lines.append(f"{gemm.format(16)}fallback kernel=- reason=no_workload")
        lines += [f"(CommandActor pid={pid}) [2026-12-16 03:00:00 PID{pid}] aklr weight epoch {n} (end_weight_update): "
                  "0 callbacks, weight_loader on 784 of 966 parameters" for n in range(1, epochs + 1)]  # fmt: skip
    return "\n".join(lines) + "\n"


def make_checkout(root: Path) -> Path:
    """An AKLR checkout with the GEMM schema the recipe registers, qualified."""
    (root / SCHEMA).parent.mkdir(parents=True)
    axes = {
        "m": {"type": "var"},
        "n": {"type": "const", "value": 2048},
        "k": {"type": "const", "value": 4096},
    }
    (root / SCHEMA).write_text(json.dumps({"contract_id": "gemm@1.0", "name": "gemm_n2048_k4096", "kernel": KERNEL, "axes": axes,
                                           "workloads": [{"axes": {"m": m}, "accuracy": "passed", "speedup": 1.5} for m in ROWS]}))  # fmt: skip
    (root / "aklr" / "__init__.py").write_text("")
    return root


# ------------------------------------------------------------------ the daily job


def daily_job(tmp_path: Path, patch: pytest.MonkeyPatch, log: str, *flags: str) -> SimpleNamespace:
    """The committed recipe's daily job on the fakes, its AKLR-on engines logging `log`."""
    out, sweep_commands = tmp_path / "out", run_daily.sweep_commands

    def on_a_free_port(command: dict) -> dict:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            return {**command, "cmd": [*command["cmd"], *SHORT, "--port", str(probe.getsockname()[1])]}

    def calibration(_path) -> dict:
        raw = json.loads((out / "sweep" / "sweep_raw.json").read_text())
        # a noise no timing of a loaded machine reaches: the fakes are equally fast, and the sweep must not say otherwise
        points = dict.fromkeys(("decode_bs4", "decode_bs1", "prefill_s"), {"sigma_pair_pct": 50.0})
        return {"protocol_id": raw["protocol_id"], "floor_pct": 0.5, "points": points}

    (tmp_path / "miles_runner.sh").write_text(f"exec python3 {FAKES / 'miles_runner.py'}\n")
    (tmp_path / "aklr_lines.log").write_text(log)
    patch.setattr(run_daily, "MILES_RUNNER", tmp_path / "miles_runner.sh")
    patch.setattr(run_daily, "sweep_commands", lambda ctx: [on_a_free_port(c) for c in sweep_commands(ctx)])
    patch.setattr(run_daily.sweep_verdict, "load_calibration", calibration)
    patch.setattr(run_daily, "check_eval_sets", lambda *_: None)
    patch.setattr(run_daily.signal, "signal", lambda *_: None)  # pytest keeps its own handlers
    patch.setenv("PYTHONPATH", str(FAKES))
    patch.setenv("RL_BENCH_SERVER_POLL_S", "0.05")
    patch.setenv("AKLR_STRAY", "1")  # the caller's own AKLR settings reach neither arm
    patch.setenv("FAKE_AKLR_LINES", str(tmp_path / "aklr_lines.log"))
    assert (
        plan.main(
            ["--commit", SHA, "--aiter-mode", "stack", "--aiter-sha", AITER, "--out", str(tmp_path / "plan")]
        )
        == 0
    )
    (planned,) = (tmp_path / "plan").rglob("plan.json")
    made = json.loads(planned.read_text())
    code = run_daily.main(
        ["--model-id", MODEL, "--out", str(out), "--local", str(tmp_path / "local"), "--eval-dir", "/eval", "--node", NODE,
         "--aklr-root", str(make_checkout(tmp_path / "aklr")), "--aklr-sha", SHA, "--aiter-mode", "stack", "--aiter-sha", AITER,
         "--plan", str(planned), "--image-digest", made["image"]["digest"], *flags])  # fmt: skip
    summary = json.loads((out / "daily_summary.json").read_text())
    return SimpleNamespace(code=code, summary=summary, out=out, plan=planned, run_key=made["run_key"])


def publish(run: SimpleNamespace, section: Path) -> dict | None:
    """latest.json after `run` was published into the site's section."""
    assert report.main(["daily", "--run-dir", str(run.out), "--plan", str(run.plan), "--job", "42",
                        "--run-url", "https://example.test/42", str(section)]) == 0  # fmt: skip
    latest = section / "rl_e2e" / "latest.json"
    return json.loads(latest.read_text()) if latest.is_file() else None


@pytest.fixture(scope="module")
def green(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        yield daily_job(tmp_path_factory.mktemp("green"), patch, engine_log(ALL))


def test_a_daily_run_that_holds_is_green(green):
    summary = green.summary
    assert (green.code, summary["verdict"], summary["reasons"]) == (0, "PASS", [])
    raw = json.loads(Path(summary["stages"]["sweep"]["raw"]).read_text())
    assert [(r["round"], r["gpu"]) for r in raw["rounds"]] == [(card, card) for card in range(8)]
    assert sum(r["order"][0] == "off" for r in raw["rounds"]) == 4
    pair_verdict = summary["stages"]["e2e"]["pair_verdict"]
    assert (
        pair_verdict["reported_not_gated"]["common_legal_steady_steps"]["on"]["e2e_effective_tok_per_gpu_s"]
        == 1280.0
    )
    assert pair_verdict["checks"]["4_convergence_risk_screen"]["metrics"]["abs_diff"]["on"] == 0.007
    assert summary["dispatch_table"]["contracts"][0]["kernels"] == [SERVED_BY]


def test_the_two_arms_differ_in_aklr_alone(green):
    off, on = (json.loads((green.out / f"env_daily_aklr_{arm}.json").read_text()) for arm in ("off", "on"))
    differing = {k for k in off.keys() | on.keys() if off.get(k) != on.get(k)} - {"_"}
    assert differing == {"AKLR_ENABLE", "AKLR_SRC", "AKLR_TRACE", "AKLR_AITER_PLUGIN", "RUN_NAME", "EXTRA_MILES_ARGS",
                         "RL_EVAL_SCORES_FILE"}  # fmt: skip
    assert "AKLR_STRAY" not in off.keys() | on.keys()
    assert off["EXTRA_MILES_ARGS"].replace("aklr_off", "aklr_on") == on["EXTRA_MILES_ARGS"]


def test_a_green_run_is_published_under_its_run_key_without_where_it_ran(green, tmp_path):
    latest = publish(green, tmp_path / "rl")
    (group,) = latest["groups"].values()
    assert (group["run_key"], group["complete"], group["verdict"]) == (green.run_key, True, "PASS")
    assert latest["last_green"]["daily"]["aklr_sha"] == SHA
    published = "".join(p.read_text() for p in (tmp_path / "rl").rglob("*") if p.is_file())
    assert NODE.rpartition("-")[0] in published
    for private in (NODE, str(green.out), str(green.out.parent / "local"), "10.0.0.1"):
        assert private not in published


def test_a_plan_of_another_commit_is_refused(green):
    args = SimpleNamespace(
        plan=green.plan,
        model_id=MODEL,
        aklr_sha="d" * 40,
        image_digest=None,
        aiter_mode="stack",
        aiter_sha=AITER,
    )
    with pytest.raises(run_daily.ConfigError, match="not this run's"):
        run_daily.plan_of(args)


def test_a_retest_that_breaks_its_mechanisms_is_red_and_not_published(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_RIGHT_ON", "60")
    block = "[aklr op] pid=501 contract=qwen2_moe_router_experts@1.0 scenario=s point=n=1 result=served kernel=triton:s:0 reason=-"
    log = engine_log(ALL, epochs=25) + block  # and the last weight update was not counted
    run = daily_job(tmp_path, monkeypatch, log, "--measured-dir", str(tmp_path))
    assert (run.code, run.summary["verdict"], run.summary["publishable"]) == (1, "FAIL", False)
    assert sorted(run.summary["stages"]["e2e"]["pair_verdict"]["failed_checks"]) == [
        "10_routing_replay_guard", "11_final_eval", "3_weight_epochs_and_no_traceback"]  # fmt: skip
    assert "e2e:3_weight_epochs_and_no_traceback" in run.summary["fingerprint"]["weight_update_errors"]
    assert (run.out / "triage_ticket.md").is_file()
    assert publish(run, tmp_path / "rl") is None


# ------------------------------------------------------------------ the verdict

HOLD = {"sweep": {"state": "PASS", "why": ""}, "e2e": {"state": "PASS", "why": ""}}


@pytest.mark.parametrize(
    ("served", "registered", "state", "verdict"),
    [
        (ALL, REGISTERED, "SERVED", "PASS"),
        (ALL | {504: ()}, REGISTERED, "PARTIAL", "PASS"),
        ({}, REGISTERED, "NO_TARGET_SERVED", "INVALID_NO_TARGET_SERVED"),
        (ALL, None, "NOT_JUDGED", "INCOMPLETE"),
        (ALL, [], "UNREGISTERED_SERVED", "FAIL"),
    ],
)
def test_what_the_engines_served_decides_a_run_whose_stages_hold(
    tmp_path, served, registered, state, verdict
):
    ctx = {"aiter_mode": "stack", "aklr_root": str(make_checkout(tmp_path))}
    found = run_daily.judge_served(engine_log(served), registered, ctx, weight_epochs=26)
    assert found["state"] == state and found["startup_guard"]["pass"]
    assert run_daily.decide(HOLD, found)[0] == verdict


def test_an_engine_guard_that_does_not_hold_fails_a_run_that_served_everything(tmp_path):
    ctx = {"aiter_mode": "stack", "aklr_root": str(make_checkout(tmp_path))}
    found = run_daily.judge_served(engine_log(ALL, epochs=25), REGISTERED, ctx, weight_epochs=26)
    assert found["state"] == "SERVED" and run_daily.decide(HOLD, found)[0] == "FAIL"


@pytest.mark.parametrize(
    ("ratio", "asked", "codes", "board", "state"),
    [
        (1.05, 4, {}, "GAIN_CONFIRMED", "PASS"),
        (1.0, 4, {}, "INCONCLUSIVE", "PASS"),
        (0.95, 4, {}, "REGRESSION", "FAIL"),
        (1.05, 5, {}, "INVALID", "FAIL"),  # a card left no file
        (1.05, 4, {"2": 1}, "INVALID", "FAIL"),  # a card's runner failed
    ],
)
def test_only_a_regression_or_a_sweep_that_is_not_whole_fails_the_sweep(
    tmp_path, monkeypatch, ratio, asked, codes, board, state
):
    parts = {
        card: {"protocol": {"decode_bs": [4], "prefill": []}, "protocol_id": "p", "arms": {"off": {}, "on": {}},
               "comparisons": [{"role": "global", "reference": "off", "candidate": "on"}],
               "segments": [{"first_round": card, "rounds": 1, "started": "T0", "ended": "T1"}],
               "rounds": [{"round": card, "launches": [
                   {"arm": arm, "ok": True, "invalid_points": {}, "values_tok_s": {"decode_bs4": speed}}
                   for arm, speed in (("off", 1000.0), ("on", 1000.0 * ratio + card))]}]}
        for card in range(4)
    }  # fmt: skip
    (tmp_path / "raw.json").write_text(json.dumps(run_daily.merge_sweep_parts(parts, asked)))
    calibration = {"protocol_id": "p", "floor_pct": 0.5, "points": {"decode_bs4": {"sigma_pair_pct": 1.0}}}
    monkeypatch.setattr(run_daily.sweep_verdict, "load_calibration", lambda _: calibration)
    stage = run_daily.sweep_stage(
        {"raw": tmp_path / "raw.json", "exit_codes": codes}, "", tmp_path, min_rounds=3
    )
    assert (stage["board"]["state"], stage["state"]) == (board, state)


@pytest.mark.parametrize(
    ("code", "told", "state"),
    [(-15, True, "INCOMPLETE"), (-15, False, "FAIL"), (-11, True, "FAIL"), (1, True, "FAIL")],
)
def test_a_killed_arm_is_a_cut_pair_only_where_the_job_was_told_to_stop(code, told, state):
    pair = {
        "pair_verdict": {"state": "FAIL", "failed_checks": []},
        "arms": {"off": {"rc": 0}, "on": {"rc": code}},
    }
    assert run_daily.e2e_stage(pair, {"signal": 15, "source": "SIGTERM"} if told else None)["state"] == state
