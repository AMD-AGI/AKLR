# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Ruler A on a CPU: the verdict and the calibration of gates/sweep_verdict.py on made-up rounds, and
runners/rollout_sweep_abba.py against fakes/sglang, a stand-in for an SGLang server."""

from __future__ import annotations

import json
import math
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
from rl_e2e.gates import gate_common
from rl_e2e.gates import sweep_verdict as sv
from rl_e2e.runners import rollout_sweep_abba as sweep

ROOT = Path(sv.__file__).resolve().parents[1]
FAKES = Path(__file__).resolve().parent / "fakes"
POINTS = ("decode_bs32", "decode_bs1", "prefill_4k")
PROTOCOL = {
    "decode_bs": [32, 1],
    "ctx_tokens": 3072,
    "n1": 128,
    "n2": 768,
    "prefill": [{"name": "prefill_4k", "prompt_tokens": 4096, "requests": 64}],
}
CALIBRATION = {"protocol_id": "p", "floor_pct": 0.5, "points": {p: {"sigma_pair_pct": 0.8} for p in POINTS}}
GAINED, LOST = [3.0, 3.4, 2.8, 3.1], [-3.0, -3.4, -2.8, -3.1]
FLAT, WIDE = [0.4, 0.5, 0.45, 0.42], [0.3, 5.5, 1.0, 5.2]


def raw_of(diffs: dict[str, list[float]], role: str = "global") -> dict:
    """A raw file whose candidate is faster than its reference by the given percent, a round and a point."""
    rounds = len(next(iter(diffs.values())))
    launches = [
        [
            {"arm": "ref", "ok": True, "invalid_points": {}, "values_tok_s": dict.fromkeys(diffs, 1000.0)},
            {"arm": "cand", "ok": True, "invalid_points": {},
             "values_tok_s": {point: 1000.0 * math.exp(by_round[r] / 100) for point, by_round in diffs.items()}},
        ]
        for r in range(rounds)
    ]  # fmt: skip
    return {
        "protocol": PROTOCOL,
        "protocol_id": "p",
        "corpus_sha256": "c",
        "model": "m",
        "arms": {name: {"name": name, "enable": False} for name in ("ref", "cand")},
        "comparisons": [{"role": role, "reference": "ref", "candidate": "cand"}],
        "rounds": [{"round": r, "launches": launches[r]} for r in range(rounds)],
        "segments": [{"first_round": 0, "rounds": rounds}],
    }


def judge(raw: dict, **checks: int) -> dict:
    return sv.judge(raw, CALIBRATION, min_rounds=3, checks=checks)


# ------------------------------------------------------------------ the verdict


@pytest.mark.parametrize(
    ("diffs", "sigma", "state", "why"),
    [
        (GAINED, 0.8, "GAIN_CONFIRMED", "above MDE"),
        (LOST, 0.8, "REGRESSION", "below -MDE"),
        (FLAT, 0.8, "INCONCLUSIVE", "below_mde"),  # though its interval excludes zero
        (WIDE, 0.8, "INCONCLUSIVE", "ci_spans_zero"),
        ([-d for d in WIDE], 0.8, "INCONCLUSIVE", "ci_spans_zero"),
        (GAINED, 3.0, "INCONCLUSIVE", "below_mde"),
    ],
)
def test_a_point_needs_its_mean_beyond_mde_and_its_interval_beyond_zero(diffs, sigma, state, why):
    point = sv.judge_point(diffs, sigma, 0.5)
    assert point["state"] == state and why in point["why"]


def test_the_interval_is_students_and_mde_shrinks_with_the_rounds_down_to_the_floor():
    point = sv.judge_point([1.0, 2.0, 3.0, 4.0], 0.8, 0.5)
    half = 3.182 * 1.2909944 / 2
    assert (point["ci_lo_pct"], point["ci_hi_pct"]) == pytest.approx((2.5 - half, 2.5 + half), abs=1e-3)
    assert [sv.mde_pct(0.8, rounds, 0.5) for rounds in (4, 16, 64)] == pytest.approx([1.0, 0.5, 0.5])


@pytest.mark.parametrize(
    ("points", "outcome"),
    [
        ((GAINED, GAINED, GAINED), "pass"),
        ((GAINED, GAINED, FLAT), "inconclusive"),
        ((GAINED, WIDE, LOST), "regression"),
    ],
)
def test_a_run_is_as_good_as_its_weakest_point(points, outcome):
    assert judge(raw_of(dict(zip(POINTS, points))))["outcome"] == outcome


def cut_round(raw):
    raw["rounds"].pop()


def cut_arm(raw):
    raw["rounds"][1]["launches"].pop()


def fail_server(raw):
    raw["rounds"][1]["launches"][1] = {"arm": "cand", "ok": False, "error": "the server exited with 1"}


def narrow_window(raw):
    launch = raw["rounds"][1]["launches"][1]
    del launch["values_tok_s"]["decode_bs1"]
    launch["invalid_points"] = {"decode_bs1": ["window 1.800 s under 2.0 s"]}


def other_protocol(raw):
    raw["protocol_id"] = "q"


@pytest.mark.parametrize(
    ("damage", "problem"),
    [
        (cut_round, "rounds [3] were asked for"),
        (cut_arm, "round 1 arm cand was not started"),
        (fail_server, "the server exited with 1"),
        (narrow_window, "window 1.800 s"),
        (other_protocol, "not the calibration's"),
    ],
)
def test_a_run_that_is_not_a_whole_measurement_is_not_judged_on_the_rest(damage, problem):
    raw = raw_of(dict.fromkeys(POINTS, GAINED))
    damage(raw)
    verdict = judge(raw)
    assert (verdict["outcome"], verdict["comparisons"]) == ("invalid", []) and problem in verdict["problems"][
        0
    ]


def test_too_few_rounds_or_a_runner_that_failed_make_the_run_invalid():
    assert "2 rounds, 3 needed" in judge(raw_of(dict.fromkeys(POINTS, GAINED[:2])))["problems"]
    failed = judge(raw_of(dict.fromkeys(POINTS, GAINED)), runner_gpu0=0, runner_gpu3=1)
    assert failed["outcome"] == "invalid" and failed["problems"] == ["runner_gpu3 ended with exit code 1"]


# ------------------------------------------------------------------ the calibration


AA = [0.6, -0.9, 0.3, -0.5, 1.1, -0.2, 0.4, -0.7]


def test_the_command_writes_the_root_mean_square_of_the_a_a_pairs_as_sigma(tmp_path):
    raw, out = tmp_path / "aa.json", tmp_path / "calibration.yaml"
    raw.write_text(json.dumps(raw_of(dict.fromkeys(POINTS, AA), role="aa")))
    subprocess.run([sys.executable, str(ROOT / "gates" / "sweep_verdict.py"), "calibrate", "--raw", str(raw),
                    "--out", str(out), "--set", "gpu=a card"], check=True)  # fmt: skip
    calibration = sv.load_calibration(out)
    sigma = math.sqrt(sum(d * d for d in AA) / len(AA))
    assert calibration["points"]["decode_bs1"]["sigma_pair_pct"] == pytest.approx(sigma, abs=1e-4)
    assert (calibration["protocol_id"], calibration["source"]["gpu"]) == ("p", "a card")
    assert (
        sv.judge(raw_of(dict.fromkeys(POINTS, GAINED)), calibration, min_rounds=3, checks={})["outcome"]
        == "pass"
    )


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (lambda raw: raw["comparisons"][0].update(role="global"), "not an A/A run"),
        (lambda raw: raw["arms"]["cand"].update(enable=True), "not an A/A run"),
        (fail_server, "not a whole measurement"),
        (lambda raw: (cut_round(raw), raw["segments"][0].update(rounds=7)), "7 A/A rounds, 8 needed"),
    ],
)
def test_sigma_is_of_eight_whole_rounds_of_two_equal_arms(change, error):
    raw = raw_of(dict.fromkeys(POINTS, AA), role="aa")
    change(raw)
    with pytest.raises(ValueError, match=error):
        sv.calibrate(raw, {})


def test_the_committed_calibration_is_of_the_protocol_the_runner_measures():
    calibration = sv.load_calibration(ROOT / "recipes" / "sweep_mde_calibration.yaml")
    args = sweep.build_parser().parse_args(
        [
            "--model-path",
            "m",
            "--work-dir",
            "w",
            "--out",
            "o",
            "--arm",
            "a:off",
            "--compare",
            "c",
            "--rounds",
            "1",
        ]
    )
    protocol = sweep.protocol_of(args)
    assert sv.protocol_id(protocol, calibration["corpus_sha256"]) == calibration["protocol_id"]
    assert set(calibration["points"]) == set(sv.point_names(protocol))


# ------------------------------------------------------------------ the runner


def test_each_arm_starts_first_as_often_as_last():
    orders = [sweep.round_order(["a", "b"], i) for i in range(4)]
    assert orders == [["a", "b"], ["b", "a"], ["b", "a"], ["a", "b"]]


@pytest.mark.parametrize("text", ["off", "x:maybe", "on:on", "off:off,measured_dir=/w", "a:on,aklr_src=/w,colour=red", "a:on,aklr_src=/w,aiter_mode=x"])  # fmt: skip
def test_an_arm_that_is_not_one_is_refused(text):
    with pytest.raises(ValueError, match="--arm"):
        sweep.parse_arm(text)


def test_the_corpus_is_fixed_and_of_exact_lengths():
    corpus, digest = sweep.build_corpus(None, PROTOCOL)
    assert digest == sweep.build_corpus(None, PROTOCOL)[1]
    assert [len(p) for p in corpus["decode"]] == [3072] * 32 and [len(p) for p in corpus["prefill_4k"]] == [
        4096
    ] * 64
    assert len({tuple(p[:16]) for p in corpus["decode"]}) == 32  # no two prompts share their opening


def test_a_stall_in_one_pass_does_not_move_a_servers_value():
    def passed(wall_n1: float, wall_n2: float) -> dict:
        decode = {"batch_size": 1, "wall_n1_s": wall_n1, "wall_n2_s": wall_n2, "problems": []}
        prefill = {"prompt_tokens": 1000, "window_s": 2.5, "problems": []}
        return {"decode_bs32": decode | {"batch_size": 32}, "decode_bs1": decode, "prefill_4k": prefill}

    values, invalid = sweep.launch_values([passed(1.0, 5.0), passed(1.0, 7.1)], PROTOCOL)
    assert values == {"decode_bs32": 5120.0, "decode_bs1": 160.0, "prefill_4k": 400.0} and invalid == {}


def test_an_arm_runs_under_its_own_switches_not_the_callers(tmp_path, monkeypatch):
    checkout, stack = tmp_path / "checkout", tmp_path / "stack"
    (checkout / "aklr").mkdir(parents=True)
    (checkout / "aklr" / "__init__.py").write_text("")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(checkout), "/elsewhere"]))
    monkeypatch.setenv("AKLR_AITER_PLUGIN", "1")
    args = sweep.build_parser().parse_args(["--model-path", "m", "--work-dir", str(tmp_path), "--out", "o", "--arm", "a:off",
                                            "--compare", "c", "--rounds", "1", "--site", str(stack)])  # fmt: skip
    off, on = (gate_common.arm_environ(sweep.arm_env(sweep.parse_arm(text), args, tmp_path)) for text in
               ("off:off", f"on:on,aklr_src={checkout},measured_dir=/measured,aiter_mode=stack"))  # fmt: skip
    assert not any(name.startswith("AKLR_") for name in off)
    assert off["PYTHONPATH"].split(os.pathsep) == [str(stack), "/elsewhere"]
    assert (on["AKLR_MEASURED_DIR"], on["AKLR_AITER_PLUGIN"]) == ("/measured", "1") and "AKLR_TRACE" not in on
    assert on["PYTHONPATH"].split(os.pathsep) == [
        str(stack),
        str(checkout),
        str(tmp_path / "aklr_site"),
        "/elsewhere",
    ]


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def run_sweep(tmp_path: Path, *arguments: str, port: int | None = None, **env: str) -> tuple[int, dict]:
    """The runner on `arguments`, off against on, its raw file."""
    (tmp_path / "aklr").mkdir()
    (tmp_path / "aklr" / "__init__.py").write_text("")
    done = subprocess.run(
        [sys.executable, str(ROOT / "runners" / "rollout_sweep_abba.py"), "--model-path", "/no/model", "--tokenizer", "none",
         "--work-dir", str(tmp_path / "work"), "--out", str(tmp_path / "raw.json"), "--port", str(port or free_port()),
         "--arm", "off:off", "--arm", f"on:on,aklr_src={tmp_path},measured_dir={tmp_path}", "--compare", "global:off:on",
         "--n1", "20", "--n2", "120", "--decode-bs", "4", "--ctx-tokens", "64", "--prefill", "prefill_s:2048:8",
         "--min-window-s", "0.04", *arguments],
        env={**os.environ, "RL_BENCH_SERVER_POLL_S": "0.05", "PYTHONPATH": str(FAKES), "FAKE_MS_PER_STEP": "1.0",
             "FAKE_PREFILL_TOK_S": "20000", **env},
        capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    assert (tmp_path / "raw.json").is_file(), done.stderr
    return done.returncode, json.loads((tmp_path / "raw.json").read_text())


def test_the_runner_measures_rounds_of_fresh_servers_that_the_verdict_reads(tmp_path):
    code, raw = run_sweep(tmp_path, "--rounds", "3", "--first-round", "2", FAKE_OVERLAY_SPEEDUP="1.25")
    assert code == 0
    assert [(r["round"], r["order"]) for r in raw["rounds"]] == [
        (2, ["on", "off"]),
        (3, ["off", "on"]),
        (4, ["off", "on"]),
    ]
    assert len({launch["log"] for r in raw["rounds"] for launch in r["launches"]}) == 6
    points = {name: {"sigma_pair_pct": 4.0} for name in ("decode_bs4", "prefill_s")}
    calibration = {"protocol_id": raw["protocol_id"], "floor_pct": 0.5, "points": points}
    verdict = sv.judge(raw, calibration, min_rounds=3, checks={})
    decode = verdict["comparisons"][0]["points"]["decode_bs4"]
    assert decode["state"] == "GAIN_CONFIRMED" and 15 < decode["delta_pct"] < 30  # 100 * ln 1.25 = 22.3


@pytest.mark.parametrize(
    ("env", "error"),
    [
        ({"FAKE_FAIL": "start"}, "exited with 3"),
        ({"FAKE_FAIL": "generate"}, "HTTPError 500"),
        ({"FAKE_MODEL_PATH": "/another/job"}, "not this launch's checkpoint"),
    ],
)
def test_a_server_that_failed_is_in_the_raw_file_and_fails_the_run(tmp_path, env, error):
    code, raw = run_sweep(tmp_path, "--rounds", "1", **env)
    launches = raw["rounds"][0]["launches"]
    assert code == 1 and all(not launch["ok"] and error in launch["error"] for launch in launches)


def test_a_port_that_already_answers_is_not_measured(tmp_path):
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        code, raw = run_sweep(tmp_path, "--rounds", "1", port=other.getsockname()[1])
    assert code == 1 and "answers before" in raw["rounds"][0]["launches"][0]["error"]


def test_a_window_under_the_minimum_is_a_problem_not_a_number(tmp_path):
    code, raw = run_sweep(tmp_path, "--rounds", "1", "--min-window-s", "0.5")
    launch = raw["rounds"][0]["launches"][0]
    assert code == 1 and launch["ok"] and "decode_bs4" not in launch["values_tok_s"]
    assert "under 0.5 s" in launch["invalid_points"]["decode_bs4"][0]
