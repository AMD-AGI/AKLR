#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The RL mechanism gates of an AKLR pull request: which of them its changed files call for, and their run.

    run_pr_rl_gates.py plan --base REF --aklr-root DIR --labels JSON --out plan.json
    run_pr_rl_gates.py run  --base REF --aklr-root DIR --labels JSON --out DIR --model-path DIR --data JSONL
                            --gpus 0,1 --work-dir DIR --aiter-mode stack

ci.yaml's code-lint plans on a CPU (standard library only), its rl-mechanism-gate runs in the Miles image. The
changed files are git's <base>...HEAD in --aklr-root. PATH_RULES and CONTENT_RULES select
gate_weight_reload.py and gate_routing_replay.py, and moe_routing_check.py runs on each BF16
fused_moe schema that changed, or on every committed one when the provider's fused_moe code did. A pull request
without `ci:rl` beside a GPU label gets none.

The plan is {skipped, gates: {weight_reload: {run, why}, routing_replay: {run, why}, moe_routing_check: {run, schemas, why}}}; `why` says
what the diff matched, skipped or not. `run` runs each selected gate after the other, a failed one not stopping the
next, and writes <out>/pr_rl_gates.json. Exit 1 when a gate failed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

GATES = Path(__file__).resolve().parent
BENCHMARKS = GATES.parents[1]
if str(BENCHMARKS) not in sys.path:  # started by its path, as in a pod: benchmarks/ holds the packages
    sys.path.insert(0, str(BENCHMARKS))
from utils.files import read_json, write_json

RL_LABEL = "ci:rl"
GPU_LABELS = ("ci:gpu", "ci:gpu-direct")
# the gates' own scripts; a test puts stand-ins here
SCRIPTS = {
    "weight_reload": GATES / "gate_weight_reload.py",
    "routing_replay": GATES / "gate_routing_replay.py",
    "moe_routing_check": GATES / "moe_routing_check.py",
}
RESULTS = {"weight_reload": "weight_reload.json", "routing_replay": "routing_replay.json"}

# (gate, rule, the paths it matches), relative to AKLR's root
PATH_RULES: tuple[tuple[str, str, re.Pattern], ...] = (
    ("weight_reload", "weight_epoch", re.compile(r"aklr/plugins/sglang/weight_epoch\.py")),
    # the version policy decides which routes are hooked in the Miles image: the weight epoch's (weight reload), and that
    # select_experts is not (routing replay)
    ("weight_reload", "sglang_hook", re.compile(r"aklr/plugins/sglang/hook\.py")),
    ("routing_replay", "sglang_hook", re.compile(r"aklr/plugins/sglang/hook\.py")),
    # imports weight_epoch and the routes' modules: without that import no epoch is counted
    ("weight_reload", "sglang_plugin_init", re.compile(r"aklr/plugins/sglang/__init__\.py")),
    # the package that holds copies derived from weights, which an online update would leave stale
    (
        "weight_reload",
        "derived_weight_copy",
        re.compile(r"aklr/plugins/sglang/layers/k3_fp8_linear/(?!impls/).+"),
    ),
    # takes the experts sglang routed to an op, and computes on them
    ("routing_replay", "fused_moe_provider", re.compile(r"aklr/plugins/aiter/provider/fused_moe[^/]*/.+")),
    # experts picked by an AKLR kernel are what the replay would record
    ("routing_replay", "aiter_topk_provider", re.compile(r"aklr/plugins/aiter/provider/topk/.+")),
    # keeps every MoE block route on sglang's own router while the replay is on
    ("routing_replay", "moe_blocks", re.compile(r"aklr/plugins/sglang/models/moe_blocks\.py")),
    # the block routes the routing-replay gate holds to "not served", and the route of select_experts
    ("routing_replay", "qwen2_moe_block", re.compile(r"aklr/plugins/sglang/models/qwen2_moe/.+")),
    ("routing_replay", "moe_topk", re.compile(r"aklr/plugins/sglang/layers/moe_topk/.+")),
)
# (gate, rule, the files read, what their text names)
CONTENT_RULES: tuple[tuple[str, str, re.Pattern, re.Pattern], ...] = (
    (
        "weight_reload",
        "weight_epoch_api",
        re.compile(r"aklr/.+\.py"),
        re.compile(r"\b(?:on_weight_epoch_change|weight_epoch|_derived_weight_cache_error|weight_loader)\b"),
    ),
    # not the vLLM plugin's routers: the routing-replay gate starts sglang servers
    (
        "routing_replay",
        "routing_replay_api",
        re.compile(r"aklr/plugins/sglang/.+\.py"),
        re.compile(r"select_experts|return_routed_experts|capture_routed_experts"),
    ),
)

BF16_SCHEMAS = "aklr/plugins/aiter/provider/fused_moe*/impls/*/*/*.json"
BF16_CONTRACT = "fused_moe_bf16"  # fused_moe's own schemas hold fp4 experts
# decides which calls reach a kernel, and holds the reference moe_routing_check.py judges against
PROVIDER_CODE = re.compile(r"aklr/plugins/aiter/provider/fused_moe[^/]*/(?!impls/).+")
# the one shape moe_routing_check.py builds its tensors at
MOE_CHECK_SHAPE = {"model_dim": 2048, "inter_dim": 512, "n_experts": 256, "topk": 8}


def skip_reason(labels: list[str]) -> str | None:
    if RL_LABEL in labels and set(GPU_LABELS) & set(labels):
        return None
    return f"the RL gates run with {RL_LABEL} and a GPU label ({' or '.join(GPU_LABELS)})"


def changed_files(root: Path, base: str) -> list[str]:
    """Three dots: only the pull request's own commits count. A rename is its old path and its new one."""
    cmd = ["git", "-C", str(root), "diff", "--name-only", "--no-renames", "-z", f"{base}...HEAD"]
    return [path for path in subprocess.check_output(cmd, text=True).split("\0") if path]


def moe_schemas(root: Path, files: list[str]) -> tuple[list[str], list[str]]:
    """The schemas moe_routing_check.py runs on, and why each is or is not among them."""
    code = next((path for path in files if PROVIDER_CODE.fullmatch(path)), None)
    schemas, why = [], []
    for file in sorted(root.glob(BF16_SCHEMAS)):
        path = file.relative_to(root).as_posix()
        if path in files:
            reason = "changed BF16 fused_moe schema"
        elif code:
            reason = f"committed BF16 fused_moe schema, the provider's code changed ({code})"
        else:
            continue
        schema = read_json(file)
        if schema["contract_id"].split("@")[0] != BF16_CONTRACT:
            continue
        shape = {name: axis.get("value") for name, axis in schema["axes"].items() if name in MOE_CHECK_SHAPE}
        if shape == MOE_CHECK_SHAPE:
            schemas.append(path)
            why.append(f"{reason}: {path}")
        else:
            why.append(
                f"not checked, moe_routing_check.py is written for {MOE_CHECK_SHAPE}, not {shape}: {path}"
            )
    return schemas, why


def build_plan(root: Path, files: list[str], labels: list[str]) -> dict:
    why: dict[str, list[str]] = {"weight_reload": [], "routing_replay": []}
    for path in files:
        file = root / path
        text = file.read_text(errors="replace") if file.is_file() else ""  # deleted: its path alone
        for gate, reasons in why.items():
            rule = next((r for g, r, paths in PATH_RULES if g == gate and paths.fullmatch(path)), None)
            rule = rule or next(
                (f"{r} (content)" for g, r, paths, names in CONTENT_RULES
                 if g == gate and paths.fullmatch(path) and names.search(text)), None)  # fmt: skip
            if rule:
                reasons.append(f"{rule}: {path}")
    skipped = skip_reason(labels)
    schemas, moe_why = moe_schemas(root, files)
    if skipped:
        schemas = []
    gates = {gate: {"run": bool(reasons) and not skipped, "why": reasons} for gate, reasons in why.items()}
    gates["moe_routing_check"] = {"run": bool(schemas), "schemas": schemas, "why": moe_why}
    return {"skipped": skipped, "gates": gates}


def write_outputs(plan: dict) -> None:
    """What ci.yaml's plan step gives the job rl-mechanism-gate."""
    gates = plan["gates"]
    run_routing_replay = gates["routing_replay"]["run"] or gates["moe_routing_check"]["run"]
    if path := os.environ.get("GITHUB_OUTPUT"):
        with open(path, "a") as output:
            output.write(
                f"run_weight_reload={json.dumps(gates['weight_reload']['run'])}\nrun_routing_replay={json.dumps(run_routing_replay)}\n"
            )


def gate_steps(plan: dict, args: argparse.Namespace) -> list[dict]:
    """Each selected gate's command, in the order they run: {name, cmd, env, out}."""
    gates, out = plan["gates"], args.out.resolve()
    server_gpu, sender_gpu = args.gpus.split(",")
    steps = []
    for name in ("weight_reload", "routing_replay"):
        if not gates[name]["run"]:
            continue
        cmd = [sys.executable, str(SCRIPTS[name]), "--model-path", str(args.model_path), "--data", args.data,
               "--work-dir", str(args.work_dir / name), "--out-json", str(out / RESULTS[name]),
               "--aiter-mode", args.aiter_mode, "--server-gpu", server_gpu,
               *(["--sender-gpu", sender_gpu] if name == "weight_reload" else [])]  # fmt: skip
        steps.append({"name": name, "cmd": cmd, "env": {}, "out": str(out / RESULTS[name])})
    for schema in gates["moe_routing_check"]["schemas"]:
        result = out / "moe_routing_check" / Path(schema).parent.name / Path(schema).name
        steps.append(
            {
                "name": f"moe_routing_check:{schema}",
                "cmd": [
                    sys.executable,
                    str(SCRIPTS["moe_routing_check"]),
                    str(args.aklr_root / schema),
                    str(result),
                ],
                "env": {"CUDA_VISIBLE_DEVICES": server_gpu, "HIP_VISIBLE_DEVICES": server_gpu},
                "out": str(result),
            }
        )
    return steps


def run(plan: dict, args: argparse.Namespace) -> int:
    steps = gate_steps(plan, args)
    if not steps:
        print(f"[pr-rl-gates] no gate runs: {plan['skipped'] or 'the diff matches none'}", flush=True)
    for step in steps:
        print(f"[pr-rl-gates] {step['name']}: {shlex.join(step['cmd'])}", flush=True)
        start = time.time()
        step["rc"] = subprocess.run(step["cmd"], env={**os.environ, **step["env"]}).returncode
        step["wall_s"] = round(time.time() - start, 1)
        print(f"[pr-rl-gates] {step['name']}: exit {step['rc']} after {step['wall_s']} s", flush=True)
    passed = all(step["rc"] == 0 for step in steps)
    write_json(args.out / "pr_rl_gates.json", {"plan": plan, "gates": steps, "pass": passed})
    return 0 if passed else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run"):
        sub = commands.add_parser(name)
        sub.add_argument("--base", required=True, help="the pull request's base")
        sub.add_argument("--aklr-root", type=Path, required=True, help="the checkout, at the head")
        sub.add_argument("--labels", type=json.loads, required=True, help="a JSON list")
        sub.add_argument(
            "--out", type=Path, required=True, help="plan: the file; run: the results' directory"
        )
        if name == "run":
            sub.add_argument("--model-path", type=Path, required=True, help="the checkpoint the gates serve")
            sub.add_argument("--data", required=True, help="a jsonl with a 'prompt' field (dapo-math-17k)")
            sub.add_argument("--gpus", required=True, help="the servers' card, the weight sender's")
            sub.add_argument("--work-dir", type=Path, required=True, help="server logs and AKLR's caches")
            sub.add_argument("--aiter-mode", required=True, choices=("image", "stack"))
    args = parser.parse_args(argv)
    plan = build_plan(args.aklr_root, changed_files(args.aklr_root, args.base), args.labels)
    if args.command == "run":
        return run(plan, args)
    write_json(args.out, plan)
    write_outputs(plan)
    return 0


if __name__ == "__main__":
    sys.exit(main())
