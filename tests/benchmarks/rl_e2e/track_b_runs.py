# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""What the tests of plan.py and run_track_b.py share: plans, engine logs, an AKLR checkout's registered schema, and
the two commands on tests/benchmarks/rl_e2e/fakes: an SGLang server that sleeps as a decode batch would, and a
stand-in for the Miles runner that leaves the logs of the G3 pair of 2026-12-16."""

from __future__ import annotations

import json
import socket
from pathlib import Path

import yaml
from rl_e2e import eval_sets, run_track_b
from rl_e2e import plan as planner
from rl_e2e.gates import verify_bench_contract, verify_target_served
from rl_e2e.gates.sweep_verdict import protocol_id
from rl_e2e.runners import rollout_sweep_abba

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / "benchmarks" / "rl_e2e"
FIXTURE = HERE / "fixtures" / "g3_pair_20261216"
RECIPE = yaml.safe_load((ROOT / "recipes" / "rl_e2e.yaml").read_text())
MODEL = "qwen35-35b-a3b"
SHA, AITER = "c" * 40, "a" * 40
GEMM_SCHEMA = "aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n2048_k4096/87d35e92dce4692c.json"
GEMM_KERNEL = {
    "language": "flydsl",
    "entry_point": "gemm",
    "sources": [{"path": "gemm.py", "content": "def gemm(): pass"}],
}
KERNEL_REF = f"flydsl:gemm_n2048_k4096:{verify_bench_contract.kernel_hash(GEMM_KERNEL)[:12]}"
REGISTERED = RECIPE["models"][MODEL]["track_b"]["expect_served"]["stack"]
PIDS = (501, 502, 503, 504)
ALL = dict.fromkeys(PIDS, (1, 2, 4, 8))  # every scheduler serves the GEMM at every registered row count


def make_plan(out: Path, *flags: str) -> dict:
    """The one group of a plan, with its plan.json as `made` where there is one."""
    argv = ["--commit", SHA, "--aiter-mode", "stack", "--aiter-sha", AITER, "--out", str(out), *flags]
    assert planner.main(argv) == 0
    (group,) = json.loads((out / "manifest.json").read_text())["groups"]
    return {**group, "made": json.loads((out / group["plan"]).read_text()) if "plan" in group else None}


def engine_log(served: dict[int, tuple[int, ...]], *, provider: bool = True) -> str:
    """The AKLR lines of four engines' schedulers: each confirmed its hooks (and that the stack AITER asks AKLR),
    served the GEMM at the row counts given and fell back at 16."""
    routes, lines = ",".join(verify_target_served.REQUIRED_ROUTES), []
    for pid in PIDS:
        if provider:
            lines.append(f"aklr aiter_provider status; role=scheduler pid={pid} aiter_plugin=1 enabled=aklr asks_aklr=true "
                         "kill_switch=false config_source=api eligible_ops=gemm_a16w16:1")  # fmt: skip
        lines.append(f"aklr applied 9/9 sglang hooks on sglang 1.0.1.dev99; role=scheduler pid={pid} targets=sglang.x.init,{routes}")  # fmt: skip
        lines.append(f"[aklr plugin] pid={pid} framework=sglang target=sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward "
                     "route=aklr.plugins.sglang.models.qwen3_5.api._gdn_forward result=fallback reason=no_workload")  # fmt: skip
        gemm = f"[aklr op] pid={pid} contract=gemm@1.0 scenario=gemm_n2048_k4096 point=m={{}},n=2048,k=4096 result="
        lines += [f"{gemm.format(m)}served kernel={KERNEL_REF} reason=-" for m in served.get(pid, ())]
        lines.append(f"{gemm.format(16)}fallback kernel=- reason=no_workload")
    return "\n".join(lines) + "\n"


def free_ports() -> int:
    """A port base whose next eight ports are free now."""
    for base in range(33000, 60000, 97):
        try:
            for port in range(base, base + 8):
                with socket.socket() as probe:
                    probe.bind(("127.0.0.1", port))
            return base
        except OSError:
            continue
    raise RuntimeError("no free port block")


# the sweep's protocol shortened to tenths of a second a server
SWEEP_ARGS = ["--tokenizer", "none", "--n1", "20", "--n2", "120", "--decode-bs", "4,1", "--ctx-tokens", "64",
              "--prefill", "prefill_s:2048:8", "--min-window-s", "0.04"]  # fmt: skip
POINTS = ("decode_bs4", "decode_bs1", "prefill_s")
PROBLEMS = {"math500_100": 20}


def stand_ins(tmp_path: Path, patch, *, on_log: str = "", scores: dict | None = None) -> list[str]:
    """The world of a job on the stand-ins, in this process: the arguments that name it. The recipe is the committed
    one with the pair (and the long run) at the 12 steps of the fixture's logs and a made-up eval of 20 problems;
    `scores` are an arm's 0 / 1 by problem ({"off": [...], "on": [...]}), 15 of 20 right where it names none."""
    args = rollout_sweep_abba.build_parser().parse_args(
        ["--model-path", "m", "--work-dir", "w", "--out", "o", "--arm", "a", "--compare", "c", "--rounds", "1", *SWEEP_ARGS])  # fmt: skip
    protocol = rollout_sweep_abba.protocol_of(args)
    sigma = {point: {"sigma_pair_pct": 4.0} for point in POINTS}
    calibration = {"protocol_id": protocol_id(protocol, rollout_sweep_abba.build_corpus(None, protocol)[1]), "floor_pct": 0.5, "points": sigma}  # fmt: skip
    (tmp_path / "calibration.yaml").write_text(yaml.safe_dump(calibration))

    questions = tmp_path / "eval" / "math500_100.jsonl"
    questions.parent.mkdir()
    questions.write_text("".join(json.dumps({"prompt": [], "label": str(i)}) + "\n" for i in range(20)))
    sets = [
        {
            "name": "math500_100",
            "file": questions.name,
            "problems": 20,
            "sha256": eval_sets.sha256_file(questions),
        }
    ]
    manifest = {"schema": eval_sets.MANIFEST_SCHEMA, "name": "fixed_eval_test", "problems": 20,
                "sha256": eval_sets.set_digest(sets), "sets": sets}  # fmt: skip
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))

    config = yaml.safe_load(yaml.safe_dump(RECIPE))
    daily, long_run = (config["models"][MODEL][track] for track in ("track_b", "convergence"))
    daily["sweep"]["calibration"] = str(tmp_path / "calibration.yaml")
    daily["e2e"].update(steps=12, skip_first=3, min_steady_steps=6)
    daily["evidence"]["steps"] = 4
    long_run.update(steps=12)
    long_run["eval"]["interval"] = 12
    for section in (daily["e2e"], long_run):
        section["eval"]["sets"] = str(tmp_path / "manifest.json")
    (tmp_path / "rl_e2e.yaml").write_text(yaml.safe_dump(config))

    # the head of a Miles log: its dump of the arguments it took
    order = "  rollout_seed ......... 42\n  rollout_shuffle ......... True\n  seed ......... 1234\n"
    (tmp_path / "off.log").write_text(order + (FIXTURE / "g3_aklr_off.log.txt").read_text())
    (tmp_path / "on.log").write_text(order + on_log + (FIXTURE / "g3_aklr_on.log.txt").read_text())
    out = tmp_path / "out"
    out.mkdir()
    (out / "mem_monitor_job.csv").write_text((FIXTURE / "mem_monitor.csv.txt").read_text())
    for arm, window in (("off", "1797410956,1797412560"), ("on", "1797412580,1797414207")):
        right = (scores or {}).get(arm, [1] * 15 + [0] * 5)
        (tmp_path / f"scores_{arm}.json").write_text(json.dumps({"math500_100": right}))
        for name in (f"track_b_aklr_{arm}", f"l4_aklr_{arm}_seed1234"):
            patch.setenv(f"STUB_WINDOW_{name}", window)
            patch.setenv(f"STUB_EVAL_SCORES_{name}", str(tmp_path / f"scores_{arm}.json"))
        patch.setenv(f"STUB_LOG_{arm.upper()}", str(tmp_path / f"{arm}.log"))
    for name, value in (("PYTHONPATH", str(HERE / "fakes")), ("RL_BENCH_SERVER_POLL_S", "0.05"),
                        ("FAKE_MS_PER_STEP", "1.0"), ("FAKE_PREFILL_TOK_S", "20000")):  # fmt: skip
        patch.setenv(name, value)

    commands = run_track_b.sweep_commands
    patch.setattr(run_track_b, "PORT_BASE", free_ports())
    patch.setattr(run_track_b, "MILES_RUNNER", HERE / "fakes" / "miles_runner_stub.sh")
    patch.setattr(
        run_track_b,
        "sweep_commands",
        lambda ctx: [{**c, "cmd": c["cmd"] + SWEEP_ARGS} for c in commands(ctx)],
    )
    patch.setattr(run_track_b.signal, "signal", lambda *_: None)  # pytest keeps its own handlers
    return ["--config", str(tmp_path / "rl_e2e.yaml"), "--model-id", MODEL, "--out", str(out), "--local", str(tmp_path / "local"),
            "--aklr-sha", SHA, "--aiter-mode", "stack", "--aiter-sha", AITER, "--image-digest", RECIPE["image"].rsplit("@", 1)[1],
            "--eval-dir", str(questions.parent), "--stamp", "20261220", "--node", "mi355x-test"]  # fmt: skip
