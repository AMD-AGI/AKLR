# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""What a run publishes into the site's section, what it never publishes, and the page it is shown on."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from rl_e2e import report

SHA, GREEN = "c" * 40, "a" * 40
GROUP = "qwen35-35b-a3b/mi355x-8gpu/track_b"
RUN_URL = "https://github.com/AMD-AGI/AKLR/actions/runs/42"
NODE_OUT = "/shared_nfs/team/rl/out"
PRIVATE = ("/shared_nfs", "/root/", "/mnt/", "192.0.2.", "whitelist-123")
CHROMIUM = next(
    iter(sorted((Path.home() / ".cache/ms-playwright").glob("chromium-*/chrome-linux*/chrome"))), None
)


def steady(step_s: float, tok_s: float) -> dict:
    return {"global_step_time_mean_s": step_s, "e2e_effective_tok_per_gpu_s": tok_s, "rollout_wait_s": 30.0,
            "actor_update_s": 40.0, "ref_logprob_s": 10.0, "weight_sync_s": 4.0}  # fmt: skip


def run_json(arm: str) -> dict:
    return {
        "run_id": f"20261222_{arm}", "title": f"AKLR {arm}", "created_at": "2026-12-22T09:38:00Z", "mode": "async",
        "phase": "track_b", "status": "pass", "same_node_group": "track_b_mi355x-whitelist-123_20261222",
        "environment": {"node_tag": "mi355x-whitelist-123"}, "versions": {"aklr_enabled": arm == "on", "aklr_commit": None},
        "step_time_breakdown": {"global_step_time_mean_s": 95.0, "e2e_effective_tok_per_gpu_s": 1290.0},
        "health_metrics": {"abs_diff_mean": 0.006, "train_rollout_kl_mean": 0.0002, "gate_pass": True},
        "per_step": [{"step": 0, "step_time_s": 200.0}, {"step": 1, "step_time_s": 95.0}],
    }  # fmt: skip


G3 = {
    "state": "PASS", "regime": "rollout_bound", "failed_checks": [],
    "checks": {
        "3_weight_epochs_and_no_traceback": {"pass": True, "expected_epochs": 26, "last_epoch": 26},
        "5_steady_state": {"arms": {"on": {"classes": {"0": "cold_start", "1": "steady"}}}},
        "7_rollout_peak_hbm": {"pass": True, "stat": "p95", "off": 216.2, "on": 216.3},
    },
    "reported_not_gated": {"common_legal_steady_steps": {"steps": [1], "off": steady(100.0, 1000.0), "on": steady(90.0, 1100.0)}},
}  # fmt: skip
SWEEP_RAW = {
    "protocol": {"decode_bs": [8], "prefill": [{"name": "prefill_4k", "prompt_tokens": 4096, "requests": 8}]},
    "rounds": [{"launches": [{"arm": "off", "values_tok_s": {"decode_bs8": v}}, {"arm": "on", "values_tok_s": {"decode_bs8": 2 * v}}]}
               for v in (100.0, 104.0, 120.0)],
}  # fmt: skip


def summary(**changes) -> dict:
    return {
        "track": "B", "run_id": "20261222r42_track_b_qwen", "model_id": "qwen35-35b-a3b", "target": "mi355x-8gpu",
        "verdict": "PASS", "reasons": [], "publish": True, "publishable": True, "schemas": "committed", "measured_dir": None,
        "aklr_sha": SHA, "image_digest": "sha256:d", "run_key": "k" * 64, "node": "mi355x-whitelist-123",
        "started": "2026-12-22T09:38:00Z", "ended": "2026-12-22T11:28:00Z", "out_dir": NODE_OUT, "local_dir": "/root/rl_local",
        "config": "/root/snap/recipes/rl_e2e.yaml", "windows": {"sweep": [1000, 1060]},
        "stages": {
            "sweep": {"state": "PASS", "why": "gained", "raw": f"{NODE_OUT}/sweep/sweep_raw.json", "cards": [0, 1],
                      "board": {"state": "GAIN", "rounds": 3, "points": {"decode_bs8": {"state": "GAIN_CONFIRMED", "delta_pct": 100.0}}}},
            "e2e": {"state": "PASS", "g3": G3, "verdict_file": f"{NODE_OUT}/e2e/g3_e2e_ab.json",
                    "why": "engine at 192.0.2.17:20000, weights in /mnt/nvme0/scratch/hub",
                    "run_ids": {"off": "20261222_off", "on": "20261222_on"},
                    "run_json": {arm: f"{NODE_OUT}/e2e/20261222_{arm}.json" for arm in ("off", "on")}},
        },
        "served": {"state": "SERVED", "registered": 4, "qualified": 4, "startup_guard": {"pass": True}, "expected_ops": {"problems": []}},
        "table_a": {"from": "track_b_aklr_on", "contracts": [{"contract": "gemm@1.0"}], "ops": [], "routes": []},
    } | changes  # fmt: skip


@pytest.fixture
def publish(tmp_path):
    """Publish a made-up daily run into one section, as commit_site_data.sh calls the command."""
    section, run_dir = tmp_path / "rl", tmp_path / "run"

    def call(plan: dict | None = None, **changes) -> int:
        made = summary(**changes)
        files = {"track_b_summary.json": made, "sweep/sweep_raw.json": SWEEP_RAW, "e2e/g3_e2e_ab.json": G3,
                 "e2e/20261222_off.json": run_json("off"), "e2e/20261222_on.json": run_json("on")}  # fmt: skip
        for name, content in files.items():
            (run_dir / name).parent.mkdir(parents=True, exist_ok=True)
            (run_dir / name).write_text(json.dumps(content))
        (run_dir / "gpu_util_job.log").write_text(
            "1030 60.0 60 60\n2000 70.0 70 70\nmean GPU use 66.5% over 111 min\n"
        )
        planned = {
            "track": "track_b",
            "model_id": made["model_id"],
            "run_key": made["run_key"],
            "run_key_parts": {"seed": 1},
        }
        (tmp_path / "plan.json").write_text(json.dumps(planned | (plan or {})))
        return report.main(["track-b", "--run-dir", str(run_dir), "--plan", str(tmp_path / "plan.json"), "--job", "42",
                            "--run-url", RUN_URL, str(section)])  # fmt: skip

    def read(name: str) -> dict:
        return json.loads((section / name).read_text())

    return SimpleNamespace(run=call, read=read, section=section)


# ------------------------------------------------------------------ a published run


def test_a_green_run_is_the_group_the_planner_skips_on_and_the_last_green_commit(publish):
    assert publish.run() == 0
    latest = publish.read("rl_e2e/latest.json")
    group = latest["groups"][GROUP]
    assert (group["run_key"], group["run_key_parts"]) == ("k" * 64, {"seed": 1})
    assert (group["complete"], group["verdict"], group["aklr_sha"]) == (True, "PASS", SHA)
    assert latest["last_green"]["track_b"]["aklr_sha"] == SHA


@pytest.mark.parametrize(
    ("verdict", "sweep", "complete"), [("FAIL", "FAIL", True), ("INCOMPLETE", "INCOMPLETE", False)]
)
def test_a_run_that_is_not_green_is_published_as_it_is_and_does_not_move_the_last_green(
    publish, verdict, sweep, complete
):
    publish.run(run_id="20261221r1_track_b_qwen", aklr_sha=GREEN, started="2026-12-21T09:00:00Z")
    stages = summary()["stages"] | {"sweep": {"state": sweep, "why": "REGRESSION"}}
    assert publish.run(verdict=verdict, stages=stages) == 0
    latest, board = publish.read("rl_e2e/latest.json"), publish.read("manifest.json")["track_b"]
    assert (latest["groups"][GROUP]["verdict"], latest["groups"][GROUP]["complete"]) == (verdict, complete)
    assert latest["last_green"]["track_b"]["aklr_sha"] == GREEN
    assert [(p["aklr_sha"], p["verdict"]) for p in board["history"]] == [(GREEN, "PASS"), (SHA, verdict)]
    assert board["latest"] == summary()["run_id"]


def test_the_page_gets_the_pair_the_sweep_and_the_jobs_utilization(publish):
    publish.run()
    (entry,) = publish.read("manifest.json")["track_b"]["runs"]
    e2e, sweep = entry["e2e"], entry["sweep"]
    assert e2e["delta_pct"] == {"step_time": -10.0, "e2e_tok_per_gpu_s": 10.0, "rollout_wait": 0.0}
    assert e2e["arms"]["off"]["segments"]["other_s"] == 16.0
    assert [row["class"] for row in e2e["per_step"]["on"]] == ["cold_start", "steady"]
    assert e2e["mechanisms"]["weight_epochs"]["expected"] == 26 and e2e["mechanisms"]["r3_guard"] is None
    assert [(p["name"], p["kind"], p["tok_s"]) for p in sweep["points"]] == [
        ("decode_bs8", "decode", {"off": 104.0, "on": 208.0}), ("prefill_4k", "prefill", {"off": None, "on": None})]  # fmt: skip
    assert entry["table_b"]["status"] == "NOT_RUN"
    assert (
        entry["gpu_util"]["job_mean_pct"] == 66.5
        and entry["gpu_util"]["by_stage"]["sweep"]["mean_pct"] == 60.0
    )


def test_the_section_is_the_page_its_data_and_its_entry_on_the_home_page(publish):
    publish.run()
    script = (publish.section / "data.js").read_text()
    assert json.loads(script.split("window.RL_MANIFEST = ", 1)[1].rstrip(";\n")) == publish.read(
        "manifest.json"
    )
    assert (publish.section / "index.html").read_text() == report.PAGE.read_text()
    entry = publish.read("section.json")
    run = {"run_id": "42", "run_url": RUN_URL, "commit": SHA}
    assert (entry["id"], entry["path"], entry["targets"], entry["last_run"]) == ("rl", "index.html", 1, run)

    latest = publish.read("rl_e2e/latest.json")
    latest["groups"]["other"] = {"verdict": "a verdict the home page does not know"}
    (publish.section / "rl_e2e/latest.json").write_text(json.dumps(latest))
    assert report.main(["manifest", str(publish.section)]) == 0
    entry = publish.read("section.json")
    assert entry["status_counts"] == {"ok": 1, "failed": 1} and entry["last_run"] == run


def test_a_section_without_a_result_is_not_made(tmp_path):
    assert report.main(["manifest", str(tmp_path)]) == 0 and list(tmp_path.iterdir()) == []


# ------------------------------------------------------------------ what is not published


@pytest.mark.parametrize(
    "change",
    [{"publish": False}, {"measured_dir": "/shared_nfs/v/schemas"}, {"schemas": "AKLR_MEASURED_DIR"}],
)
def test_a_retest_or_a_run_on_uncommitted_schemas_writes_nothing(publish, change):
    assert publish.run(**change) == 0 and not publish.section.exists()


@pytest.mark.parametrize(
    ("change", "plan", "said"),
    [
        ({"verdict": "RUNNING"}, {}, "not a finished daily run"),
        ({"track": "A"}, {}, "not a finished daily run"),
        ({}, {"run_key": "x" * 64}, "is not the run's"),
        ({}, {"model_id": "other"}, "another track or model"),
    ],
)
def test_an_unfinished_run_or_one_of_another_plan_is_refused(publish, capsys, change, plan, said):
    assert publish.run(plan, **change) == 2
    assert said in capsys.readouterr().err and not publish.section.exists()


@pytest.mark.parametrize(
    ("verdict", "because"),
    [
        ("INVALID_NO_TARGET_SERVED", "INVALID_NO_TARGET_SERVED"),
        ("INCOMPLETE", "NOT_JUDGED: no op-level trace"),
    ],
)
def test_a_run_without_a_gain_card_replaces_what_it_published_before_and_stays_out_of_the_history(
    publish, verdict, because
):
    publish.run()
    assert publish.run(verdict=verdict, publishable=False, gain_card_blocked_because=because) == 0
    board = publish.read("manifest.json")["track_b"]
    assert (board["runs"], board["history"], board["groups"], board["last_green"]) == ([], [], {}, None)
    assert [(e["verdict"], e["blocked_because"]) for e in board["invalid"]] == [(verdict, because)]


def test_no_path_address_or_node_number_is_published(publish):
    publish.run()
    texts = {
        p.name: p.read_text() for p in publish.section.rglob("*") if p.suffix in (".json", ".js", ".txt")
    }
    assert not [(name, private) for name, text in texts.items() for private in PRIVATE if private in text]
    raw = publish.read("gates/20261222r42_track_b_summary.json")
    assert raw["stages"]["sweep"]["raw"] == "<results>/sweep/sweep_raw.json"
    assert raw["stages"]["e2e"]["why"] == "engine at <ip>:20000, weights in <node-local>"
    assert raw["config"] == "<bench>/recipes/rl_e2e.yaml"


def test_a_node_tag_keeps_its_kind_and_a_target_its_name():
    dirty = ["mi355x-safe-0456", "track_b_mi355x-whitelist-123_20261222", "mi355x-8gpu"]
    assert report.sanitize(dirty) == ["mi355x-safe", "track_b_mi355x-whitelist_20261222", "mi355x-8gpu"]


# ------------------------------------------------------------------ a long run


@pytest.fixture
def long_run(tmp_path, monkeypatch):
    """Publish a long run whose verdict is given: the rules themselves are test_convergence_verdict.py's."""
    section, out = tmp_path / "rl", tmp_path / "out"
    (out / "l4").mkdir(parents=True)
    (out / "gpu_util_job.log").write_text("1030 60.0 60 60\nmean GPU use 55.5% over 90 min\n")
    asked = []

    def call(
        *flags: str,
        state: str = "BASELINE_CALIBRATING",
        priority: str = "P2",
        seed: int = 1234,
        planned_seed: int = 1234,
    ) -> int:
        verdict = {"state": state, "priority": priority, "role": "baseline", "why": [], "comparison": None, "band": None,
                   "baselines": {"label": "1/3", "band": "b"}, "recheck": {"is_recheck": False}, "time_to_target": {},
                   "eval": {"final_accuracy": 0.7}, "reward": {"tail_mean": 0.5, "by_step": [0.5]}, "health": {}}  # fmt: skip
        monkeypatch.setattr(
            report.convergence_verdict, "judge_record", lambda *_, **how: asked.append(how) or verdict
        )
        record = {"run_id": f"l4_seed{seed}", "arm": "off", "seed": seed, "rc": 0, "model_id": "qwen35-35b-a3b", "run_key": "w",
                  "run_json": f"{NODE_OUT}/l4/run.json", "out_dir": NODE_OUT, "log": f"{NODE_OUT}/run.log"}  # fmt: skip
        plan = {"track": "convergence", "model_id": "qwen35-35b-a3b", "arm": "off", "target": "mi355x-8gpu", "run_key": "w",
                "run_key_parts": {"seed": planned_seed}}  # fmt: skip
        (out / "l4" / "convergence_run.json").write_text(json.dumps(record))
        (out / "l4" / "run.json").write_text(json.dumps(run_json("off")))
        (tmp_path / "plan.json").write_text(json.dumps(plan))
        return report.main(["convergence", "--judge", "--role", "baseline", "--config", "recipe.yaml", *flags,
                            "--record", str(out / "l4" / "convergence_run.json"), "--verdict", str(out / "verdict.json"),
                            "--plan", str(tmp_path / "plan.json"), str(section)])  # fmt: skip

    return SimpleNamespace(run=call, section=section, asked=asked)


@pytest.mark.parametrize(
    ("state", "priority", "complete"), [("BASELINE_CALIBRATING", "P2", True), ("FAIL", "P1", False)]
)
def test_a_long_run_is_published_with_its_verdict_under_its_plans_key(long_run, state, priority, complete):
    assert long_run.run("--register", state=state, priority=priority) == 0
    manifest = json.loads((long_run.section / "manifest.json").read_text())
    (card,) = manifest["convergence"]["verdicts"]
    assert (card["state"], card["baselines_label"], card["gpu_util_pct"]) == (state, "1/3", 55.5)
    group = manifest["track_b"]["groups"]["qwen35-35b-a3b/mi355x-8gpu/convergence/off"]
    assert (group["run_key"], group["verdict"], group["complete"]) == ("w", state, complete)
    assert [(row["run_id"], row["track"]) for row in manifest["env_ledger"]] == [("l4_seed1234", "L4")]
    assert "/shared_nfs" not in (long_run.section / "convergence" / "l4_seed1234.json").read_text()


def test_a_recheck_is_judged_against_the_verdict_that_was_published(long_run, capsys):
    long_run.run(state="NEEDS_RECHECK", priority="P5")
    assert long_run.run("--recheck-of", "l4_seed1234", seed=2345, planned_seed=2345) == 0
    assert long_run.asked[-1]["previous"]["state"] == "NEEDS_RECHECK"
    assert long_run.run("--recheck-of", "no_such_run") == 2
    assert "no such published long run" in capsys.readouterr().err


def test_a_long_run_of_another_plan_is_refused(long_run):
    assert long_run.run(planned_seed=1) == 2 and not long_run.section.exists()


# ------------------------------------------------------------------ the page


def test_the_page_loads_nothing_but_the_data_beside_it():
    page = report.PAGE.read_text()
    assert re.findall(r'<(?:script|link|img)\b[^>]*\b(?:src|href)="([^"]+)"', page) == ["data.js"]
    for token in ("fetch(", "XMLHttpRequest", "import(", "@import", "url(http"):
        assert token not in page


@pytest.mark.skipif(CHROMIUM is None, reason="no headless Chromium on this machine")
@pytest.mark.parametrize("tab", ["e2e", "sweep", "health", "env", "runs"])
def test_the_page_draws_every_view_of_a_published_run(publish, tmp_path, tab):
    publish.run()
    url = f"file://{publish.section}/index.html#{tab}"
    done = subprocess.run([str(CHROMIUM), "--headless", "--no-sandbox", "--disable-gpu", f"--user-data-dir={tmp_path}/profile",
                           "--virtual-time-budget=3000", "--dump-dom", url], capture_output=True, text=True, timeout=120)  # fmt: skip
    shown = done.stdout.split("<script", 1)[0].split("</style>", 1)[1]
    assert summary()["run_id"] in shown or tab == "runs"
    for bad in ("could not be drawn", "[object Object]", "undefined", "NaN"):
        assert bad not in shown
