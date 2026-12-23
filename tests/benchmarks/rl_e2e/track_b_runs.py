# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""What the tests of the daily job share: plans, an AKLR checkout's registered schema, engine logs, and the whole run on tests/benchmarks/rl_e2e/fakes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3] / "benchmarks" / "rl_e2e"
from rl_e2e import plan as planner
from rl_e2e import run_track_b as tb
from rl_e2e.gates import sweep_verdict as sv
from rl_e2e.gates import verify_target_served
from rl_e2e.runners import rollout_sweep_abba as sweep_runner

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "g3_pair_20261216"
SHA = "3b46035b2dbe389d314cbfc44d00757bc6498827"
DIGEST = "sha256:575347c0c913e776bf414575a6b0ebfa8b9f1397a3f29da25d2b92e537cf9691"
CONFIG = ROOT / "recipes" / "rl_e2e.yaml"
GEMM_SCHEMA = "aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n2048_k4096/87d35e92dce4692c.json"
GEMM_KERNEL = {
    "language": "flydsl",
    "entry_point": "gemm",
    "sources": [{"path": "gemm.py", "content": "def gemm(): pass"}],
}
PIDS = (501, 502, 503, 504)

# ------------------------------------------------------------------ the planner


def plan_args(tmp_path: Path, **over) -> list[str]:
    args = {"--track": "track_b", "--commit": SHA, "--gpu-runner": "aklr-safe", "--image-digest": DIGEST,
            "--aiter-mode": "stack", "--aiter-sha": "1bba3f6f", "--out": str(tmp_path / f"plan_{len(list(tmp_path.iterdir()))}"),
            "--latest": str(tmp_path / "latest.json")} | over  # fmt: skip
    return [x for pair in args.items() for x in pair if x is not None]


def make_plan(tmp_path: Path, *flags: str, **over) -> dict:
    argv = [*plan_args(tmp_path, **over), *flags]
    assert planner.main(argv) == 0
    return json.loads((Path(argv[argv.index("--out") + 1]) / "manifest.json").read_text())


def group(manifest: dict, model: str = "qwen35-35b-a3b") -> dict:
    return next(g for g in manifest["groups"] if g["model"] == model)


def publish(tmp_path: Path, manifest: dict, *, complete: bool = True, verdict: str = "PASS") -> None:
    item = group(manifest)
    (tmp_path / "latest.json").write_text(json.dumps({"schema": planner.LATEST_SCHEMA, "groups": {
        item["key"]: {"run_key": item["run_key"], "complete": complete, "verdict": verdict, "run_id": "r1",
                      "published_at": "2026-12-20T00:00:00Z"}}}))  # fmt: skip


def copied_recipes(tmp_path: Path) -> Path:
    """The files a daily plan reads, in a repository of their own: the recipe, the Miles recipe, the sweep's
    calibration and the manifest of the eval the pair is scored on."""
    repo = tmp_path / "repo"
    (repo / "recipes" / "eval_sets").mkdir(parents=True)
    for name in ("rl_e2e.yaml", "qwen35_35b_4p4_async.yaml", "sweep_mde_calibration.yaml", "eval_sets/fixed_eval_math500_v2.json",
                 "eval_sets/fixed_eval_v1.json"):  # fmt: skip
        (repo / "recipes" / name).write_text((ROOT / "recipes" / name).read_text())
    return repo


# ------------------------------------------------------------------ the sweep's layout and merge


SWEEP = {"gpus": 8, "rounds_per_gpu": 1, "rounds_serial": 4, "min_rounds": 3}


def ctx(tmp_path: Path, **over) -> dict:
    return {"out": str(tmp_path / "out"), "work": str(tmp_path / "work"), "model_path": "/no/model", "port_base": 31000,
            "sites": ["/stack"], "fingerprint": "f", "plugins_base": "sgl_amd_mono", "aiter_jit_dir": "/jit"} | over  # fmt: skip


PROTOCOL = {"decode_bs": [4, 1], "ctx_tokens": 64, "n1": 20, "n2": 120, "prefill": [{"name": "prefill_s", "prompt_tokens": 2048, "requests": 8}],
            "min_window_s": 0.04, "temperature": 1.0, "routing_replay": True, "warmup_passes": 1, "reps": 2, "estimator": "min_wall"}  # fmt: skip
POINTS = ("decode_bs4", "decode_bs1", "prefill_s")


def part(
    card: int, on_over_off: float = 1.0, *, arms=("off", "on"), ok: bool = True, role: str = "global", **over
) -> dict:
    """One card's raw file: one round of two servers, the second arm `on_over_off` times the first's throughput."""
    launches = [{"arm": arm, "ok": ok, "position": i, "values_tok_s": {p: 1000.0 * (on_over_off if i else 1.0) for p in POINTS},
                 "invalid_points": {}, "passes": []} for i, arm in enumerate(arms)]  # fmt: skip
    if not ok:
        launches[1].update(ok=False, error="the server exited with 1")
    return {"tool": "rollout_sweep_abba", "raw_version": 1, "protocol": PROTOCOL, "corpus_sha256": "c", "protocol_id": "p",
            "model": "m", "tokenizer": "none", "arms": {a: {"name": a} for a in arms}, "arm_order": list(arms),
            "arm_identity": {a: {} for a in arms}, "fingerprint": "f",
            "comparisons": [{"role": role, "reference": arms[0], "candidate": arms[1]}],
            "rounds": [{"round": card, "order": list(arms), "launches": launches}], "rounds_rerun": [],
            "segments": [{"first_round": card, "rounds": 1, "started": f"2026-12-20T10:00:0{card}Z",
                          "ended": f"2026-12-20T10:07:0{card}Z", "gpu": card}], "note": ""} | over  # fmt: skip


CAL = {
    "calibration_version": 1,
    "protocol_id": "p",
    "floor_pct": 0.5,
    "points": {p: {"sigma_pair_pct": 1.0} for p in POINTS},
}


# ------------------------------------------------------------------ the daily reading of the sweep


def judged_board(ratios: list[float], **change) -> tuple[dict, dict]:
    raw = tb.merge_sweep_parts(
        [part(card, ratio, **change) for card, ratio in enumerate(ratios)], asked=len(ratios)
    )
    verdict = sv.judge(raw, CAL, dashboard=True)
    return verdict, tb.board_view(verdict)


# ------------------------------------------------------------------ the out-of-sample A/A run


def aa_raw(diffs_pct: list[float]) -> dict:
    """An A/A run whose paired differences at every point are these (percent)."""
    import math

    parts = []
    for card, d in enumerate(diffs_pct):
        p = part(card, math.exp(d / 100.0), arms=("off_a", "off_b"), role="aa")
        parts.append(p)
    return tb.merge_sweep_parts(parts, asked=len(diffs_pct))


# ------------------------------------------------------------------ what the AKLR-on engines served


def kernel_ref() -> str:
    from rl_e2e.gates import verify_bench_contract

    return f"flydsl:gemm_n2048_k4096:{verify_bench_contract.kernel_hash(GEMM_KERNEL)[:12]}"


REGISTERED = yaml.safe_load(CONFIG.read_text())["models"]["qwen35-35b-a3b"]["track_b"]["expect_served"][
    "stack"
]
ROUTES = ",".join(verify_target_served.REQUIRED_ROUTES)


def engine_log(served: dict[int, tuple[int, ...]], *, provider: bool = True, extra: str = "") -> str:
    """The AKLR lines of four engines' schedulers: each confirmed its hooks (and, under the stack AITER, that aiter
    asks AKLR), and served the GEMM at the row counts given."""
    lines = []
    for pid in PIDS:
        if provider:
            lines.append(f"aklr aiter_provider status; role=scheduler pid={pid} aiter_plugin=1 enabled=aklr asks_aklr=true "
                         "kill_switch=false config_source=api eligible_ops=gemm_a16w16:1")  # fmt: skip
        lines.append(
            f"aklr applied 9/9 sglang hooks on sglang 1.0.1.dev99; role=scheduler pid={pid} targets=sglang.x.init,{ROUTES}"
        )
        lines.append(f"[aklr plugin] pid={pid} framework=sglang target=sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward "
                     "route=aklr.plugins.sglang.models.qwen3_5.api._gdn_forward result=fallback reason=no_workload")  # fmt: skip
        lines.append(
            f"[aklr op] pid={pid} contract=gdn_decode@1.0 scenario=- point=- result=fallback kernel=- reason=no_workload"
        )
        lines += [f"[aklr op] pid={pid} contract=gemm@1.0 scenario=gemm_n2048_k4096 point=m={m},n=2048,k=4096 result=served "
                  f"kernel={kernel_ref()} reason=-" for m in served.get(pid, ())]  # fmt: skip
        lines.append(f"[aklr op] pid={pid} contract=gemm@1.0 scenario=gemm_n2048_k4096 point=m=16,n=2048,k=4096 result=fallback "
                     "kernel=- reason=no_workload")  # fmt: skip
    return "\n".join([*lines, extra, ""])


def served_of(checkout: str, log: str, *, ops_log="same", registered=REGISTERED, mode: str = "stack") -> dict:
    context = {"n_engines": 4, "aklr_sha": SHA, "aiter_mode": mode, "aklr_root": checkout}
    return tb.judge_served(log, log if ops_log == "same" else ops_log, registered, context)


ALL = {pid: (1, 2, 4, 8) for pid in PIDS}


# ------------------------------------------------------------------ the whole run, on the stand-ins


def free_ports(count: int = 8) -> int:
    """A port base whose next `count` ports are free now."""
    import socket

    for base in range(33000, 60000, 97):
        try:
            for offset in range(count):
                with socket.socket() as probe:
                    probe.bind(("127.0.0.1", base + offset))
            return base
        except OSError:
            continue
    raise RuntimeError("no free port block")


EVAL_PROBLEMS = 20
# the fixed eval after the last step, by problem: 15 of 20 right in each arm, one problem lost and one gained
SCORES = {"off": [1] * 15 + [0] * 5, "on": [1] * 14 + [0, 1] + [0] * 4}


def pair_eval_sets(tmp_path: Path) -> tuple[Path, Path]:
    """A fixed eval of 20 made-up problems, as rl_e2e/eval_sets.py builds one: (its manifest, the directory)."""
    from rl_e2e import eval_sets

    directory, manifest = tmp_path / "eval_sets", tmp_path / "fixed_eval_test.json"
    if not manifest.exists():
        directory.mkdir(exist_ok=True)
        (directory / "math500_100.jsonl").write_text("".join(json.dumps(
            {"prompt": [{"role": "user", "content": f"What is {i} + {i}?"}], "label": str(2 * i)}) + "\n" for i in range(EVAL_PROBLEMS)))  # fmt: skip
        sets = [{"name": "math500_100", "file": "math500_100.jsonl", "problems": EVAL_PROBLEMS,
                 "sha256": eval_sets.sha256_file(directory / "math500_100.jsonl")}]  # fmt: skip
        manifest.write_text(json.dumps(eval_sets.manifest_of("fixed_eval_test", sets)))
    return manifest, directory


def stub_config(tmp_path: Path, change=None) -> Path:
    """The recipe as the stand-ins can run it: the tests' sweep protocol's calibration, a free port block, and the
    pair shortened to the 12 steps of the fixture's logs (the G3 pair of 2026-12-16), evaluated after its last step on a made-up
    set. Everything else of the daily pair is the committed recipe's (the checks asked for, the tail window, the
    tolerance); `change(track_b)` edits it further. The committed defaults are pinned by a test of their own."""
    corpus_sha = sweep_runner.build_corpus(None, PROTOCOL)[1]
    calibration = {"calibration_version": 1, "protocol_id": sv.protocol_id(PROTOCOL, corpus_sha), "floor_pct": 0.5,
                   "points": {p: {"sigma_pair_pct": 4.0, "n_pairs": 8, "mde_pct_by_rounds": {4: 5.0, 8: 3.5}} for p in POINTS}}  # fmt: skip
    (tmp_path / "cal.yaml").write_text(yaml.safe_dump(calibration))
    config = yaml.safe_load(CONFIG.read_text())
    config["models"]["qwen35-35b-a3b"]["track_b"]["sweep"]["port_base"] = free_ports()
    config["models"]["qwen35-35b-a3b"]["track_b"]["evidence"].update(steps=5)
    config["models"]["qwen35-35b-a3b"]["track_b"]["evidence"]["kineto"]["poll_s"] = 0.1
    pair = config["models"]["qwen35-35b-a3b"]["track_b"]["e2e"]
    pair.update(steps=12, skip_first=3, min_steady_steps=6)
    pair["eval"].update(interval=12, sets=str(pair_eval_sets(tmp_path)[0]))
    if change:
        change(config["models"]["qwen35-35b-a3b"]["track_b"])
    (tmp_path / "rl_e2e.yaml").write_text(yaml.safe_dump(config))
    return tmp_path / "rl_e2e.yaml"


SWEEP_ARGS = ["--tokenizer", "none", "--n1", "20", "--n2", "120", "--decode-bs", "4,1", "--ctx-tokens", "64",
              "--prefill", "prefill_s:2048:8", "--min-window-s", "0.04"]  # fmt: skip


def run_track_b(tmp_path: Path, checkout: str, *, stages: str | None, on_log: str, mode: str = "stack", extra: tuple[str, ...] = (),
                env: dict | None = None, plan: str | None = None, change=None, scores: dict | None = None,
                eval_dir: str | None = "made") -> tuple[int, dict, Path]:  # fmt: skip
    """The job on the stand-ins. `stages` None: the daily default. `change(track_b)`: an edit of the recipe.
    `scores`: each arm's eval by problem ({"off": [...], "on": [...]}; an arm left out makes no eval). `eval_dir`:
    the made-up set's directory unless another is named (None: no --eval-dir)."""
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    (out / "mem_monitor_test.csv").write_text((FIXTURE / "mem_monitor.csv.txt").read_text())
    (tmp_path / "on.log").write_text(on_log + (FIXTURE / "g3_aklr_on.log.txt").read_text())
    config = stub_config(tmp_path, change)
    eval_dir = str(pair_eval_sets(tmp_path)[1]) if eval_dir == "made" else eval_dir
    scored = {}
    for arm in ("off", "on"):
        given = (SCORES if scores is None else scores).get(arm)
        (tmp_path / f"scores_{arm}.json").write_text(
            json.dumps({} if given is None else {"math500_100": given})
        )
        scored[f"STUB_EVAL_SCORES_track_b_aklr_{arm}"] = str(tmp_path / f"scores_{arm}.json")
    done = subprocess.run(
        [sys.executable, str(ROOT / "run_track_b.py"), "run", "--config", str(config), "--out", str(out),
         "--local", str(tmp_path / "local"), "--aklr-root", checkout, "--aklr-sha", SHA, "--aiter-mode", mode,
         "--aiter-sha", "1bba3f6f", "--image-digest", DIGEST, *(("--stages", stages) if stages else ()),
         *(("--eval-dir", eval_dir) if eval_dir else ()), "--calibration", str(tmp_path / "cal.yaml"),
         "--runner", str(Path(__file__).resolve().parent / "fakes" / "miles_runner_stub.sh"), "--stamp", "20261220", "--node", "mi355x-test",
         *(("--plan", plan) if plan else ("--run-key", "k" * 64)), *(f"--sweep-arg={a}" for a in SWEEP_ARGS), *extra],
        env={**os.environ, "RL_BENCH_SERVER_POLL_S": "0.05", "FAKE_MS_PER_STEP": "1.0", "FAKE_PREFILL_TOK_S": "20000",
             "PYTHONPATH": str(Path(__file__).resolve().parent / "fakes"), "STUB_LOG_OFF": str(FIXTURE / "g3_aklr_off.log.txt"),
             "STUB_LOG_ON": str(tmp_path / "on.log"), "STUB_WINDOW_track_b_aklr_off": "1797410956,1797412560",
             "STUB_WINDOW_track_b_aklr_on": "1797412580,1797414207", "STUB_STEP_S": "0.6", **scored, **(env or {})},
        capture_output=True, text=True, timeout=600,
    )  # fmt: skip
    (tmp_path / "run_track_b.out").write_text(done.stdout + done.stderr)
    summary = json.loads((out / "track_b_summary.json").read_text())
    return done.returncode, summary, out


# ------------------------------------------------------------------ the dashboard page


FORBIDDEN = ("fetch(", "XMLHttpRequest", "new WebSocket", "new EventSource", "localStorage", "sessionStorage", "<form",
             'type="module"', "cdn.jsdelivr", "unpkg.com", "googleapis")  # fmt: skip


AKLR_ROOT = str(Path(__file__).resolve().parents[3])  # this checkout


def plan_file(tmp_path: Path, name: str, *flags: str) -> Path:
    out = tmp_path / name
    assert planner.main(["--commit", SHA, "--gpu-runner", "aklr-gpu", "--image-digest", DIGEST, "--aiter-mode", "stack",
                         "--aiter-sha", "1bba3f6f", "--out", str(out), *flags]) == 0  # fmt: skip
    return next(out.glob("qwen35-35b-a3b/**/plan.json"))


def dry_run(tmp_path: Path, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "run_track_b.py"), "run", "--out", str(tmp_path / "o"), "--local", str(tmp_path / "l"),
         "--aklr-root", "/a", "--aklr-sha", SHA, "--aiter-mode", "stack", "--aiter-sha", "1bba3f6f", "--image-digest", DIGEST,
         "--stages", "e2e", "--dry-run", *extra], capture_output=True, text=True, timeout=60)  # fmt: skip


def cut_run(drill, tmp_path: Path) -> Path:
    """The drill's results as a job cut in its AKLR-on arm left them: the arm's runner was killed and wrote no window."""
    import shutil

    run_dir = tmp_path / "run_cut"
    shutil.copytree(drill.out, run_dir)
    summary = json.loads((run_dir / "track_b_summary.json").read_text())
    summary["out_dir"] = str(drill.out.resolve())
    on = summary["stages"]["e2e"]["arms"]["on"]
    on.update(rc=-15, window=None)
    summary["stages"]["e2e"].update(state=tb.FAIL, why="G3 FAIL")
    (run_dir / "track_b_summary.json").write_text(json.dumps(summary))
    return run_dir


def reread(run_dir: Path, checkout: str, *flags: str) -> dict:
    assert tb.main(["reread", "--run-dir", str(run_dir), "--out", "reread.json", "--aklr-root", checkout,
                    "--config", str(run_dir.parent / "rl_e2e.yaml"), *flags]) == 0  # fmt: skip
    return json.loads((run_dir / "reread.json").read_text())


def evidence_log(waits: dict[int, float], queue: dict[int, int] | None = None) -> str:
    lines = []
    for step, wait in sorted(waits.items()):
        lines.append(
            f"(RolloutManager pid=7) [2026-12-20 10:{step:02d}:00.000 rollout_executor] metrics.py:120 - perf {step}: {{'perf/rollout_time': {wait}}}"
        )
        if queue and step in queue:
            lines.append(
                f"(RolloutManager pid=7) [2026-12-20 10:{step:02d}:01.000 x] log_utils.py:60 - rollout {step}: {{'rollout/fully_async/queue_size': {queue[step]}}}"
            )
        lines.append(
            f"(MegatronTrainRayActor pid=9) [2026-12-20 10:{step:02d}:30.000 actor] perf.py:64 - perf {step}: {{'perf/step_time': 90.0}}"
        )
    return "\n".join(lines) + "\n"


HEADLESS = (
    Path.home()
    / ".cache/ms-playwright/chromium_headless_shell-1248/chrome-headless-shell-linux64/chrome-headless-shell"
)
