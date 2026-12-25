#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The RL mechanism gates of an AKLR pull request: which of them its changed files call for, and their run.

    run_pr_rl_gates.py plan --base REF --aklr-root DIR
    run_pr_rl_gates.py run  --base REF --aklr-root DIR --out DIR --model-path DIR --data JSONL --gpus 0,1 --work-dir DIR

ci.yaml's code-lint plans on a CPU (standard library only) for a pull request with ci:rl, its rl-mechanism-gate runs in
the Miles image. The changed files are git's <base>...HEAD in --aklr-root. PATHS and TEXTS select gate_weight_reload.py
and gate_routing_replay.py; moe_routing_check.py runs on each BF16 fused MoE schema that changed, or on every one when
the provider's fused MoE code did.

`plan` prints what the diff selects and why, and tells the workflow whether there is a gate to run. `run` runs each
selected gate after the other, a failed one not stopping the next, and writes <out>/pr_rl_gates.json. Exit 1 when a
gate failed.
"""

from __future__ import annotations

import argparse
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

# the gates' own scripts; a test puts stand-ins here
SCRIPTS = {
    "weight_reload": GATES / "gate_weight_reload.py",
    "routing_replay": GATES / "gate_routing_replay.py",
    "moe_routing_check": GATES / "moe_routing_check.py",
}
# by gate, the paths whose every change it guards against
PATHS = {
    "weight_reload": re.compile(
        r"""aklr/plugins/sglang/(
            weight_epoch\.py
          | hook\.py                              # its versions decide whether the Miles image hooks the epoch's routes
          | __init__\.py                          # imports weight_epoch: without that no epoch is counted
          | layers/k3_fp8_linear/(?!impls/).+     # holds copies derived from weights, which an update leaves stale
        )""",
        re.VERBOSE,
    ),
    "routing_replay": re.compile(
        r"""aklr/plugins/sglang/(
            hook\.py                              # its versions keep select_experts sglang's in the Miles image
          | models/moe_blocks\.py                 # keeps the MoE block routes on sglang's router under the replay
          | models/qwen2_moe/.+                   # those routes
          | layers/moe_topk/.+                    # the route of select_experts
        )
        | aklr/plugins/aiter/provider/(
            fused_moe[^/]*/.+                     # computes on the experts sglang routed to
          | topk/.+                               # experts an AKLR kernel picks are what the replay would record
        )""",
        re.VERBOSE,
    ),
}
# by gate, the files it also guards when their text names one of these
TEXTS = {
    "weight_reload": (
        re.compile(r"aklr/.+\.py"),
        re.compile(r"\b(on_weight_epoch_change|weight_epoch|_derived_weight_cache_error|weight_loader)\b"),
    ),
    # not the vLLM plugin's routers: the gate starts sglang servers
    "routing_replay": (
        re.compile(r"aklr/plugins/sglang/.+\.py"),
        re.compile(r"select_experts|return_routed_experts|capture_routed_experts"),
    ),
}
BF16_SCHEMAS = "aklr/plugins/aiter/provider/fused_moe_bf16/impls/*/*/*.json"
# decides which calls reach a kernel, and holds the reference moe_routing_check.py judges against
PROVIDER_CODE = re.compile(r"aklr/plugins/aiter/provider/fused_moe[^/]*/(?!impls/).+")
# the one shape moe_routing_check.py builds its tensors at
MOE_CHECK_SHAPE = {"model_dim": 2048, "inter_dim": 512, "n_experts": 256, "topk": 8}


def changed_files(root: Path, base: str) -> list[str]:
    """Three dots: only the pull request's own commits count. A rename is its old path and its new one."""
    cmd = ["git", "-C", str(root), "diff", "--name-only", "--no-renames", "-z", f"{base}...HEAD"]
    return [path for path in subprocess.check_output(cmd, text=True).split("\0") if path]


def gates_for(root: Path, files: list[str]) -> dict[str, list[str]]:
    """The weight-reload and the routing-replay gate, each with why the changed files select it (empty: they do not)."""
    why: dict[str, list[str]] = {gate: [] for gate in PATHS}
    for path in files:
        file = root / path
        text = file.read_text(errors="replace") if file.is_file() else ""  # deleted: its path alone
        for gate, reasons in why.items():
            readable, names = TEXTS[gate]
            if PATHS[gate].fullmatch(path):
                reasons.append(f"{path} changed")
            elif readable.fullmatch(path) and (named := names.search(text)):
                reasons.append(f"{path} changed, and names {named[0]}")
    return why


def moe_schemas(root: Path, files: list[str]) -> list[str]:
    """The schemas moe_routing_check.py runs on."""
    is_code_changed = any(PROVIDER_CODE.fullmatch(path) for path in files)
    schemas = []
    for file in sorted(root.glob(BF16_SCHEMAS)):
        path, axes = file.relative_to(root).as_posix(), read_json(file)["axes"]
        if path not in files and not is_code_changed:
            continue
        if {name: axes[name].get("value") for name in MOE_CHECK_SHAPE} == MOE_CHECK_SHAPE:
            schemas.append(path)
        else:
            print(f"- moe_routing_check: not {path}, it is written for {MOE_CHECK_SHAPE}")
    return schemas


def gate_commands(
    gates: dict[str, list[str]], schemas: list[str], args: argparse.Namespace
) -> dict[str, list]:
    """Each selected gate's command, in the order they run."""
    out = args.out.resolve()
    server_gpu, sender_gpu = args.gpus.split(",")
    commands = {}
    for gate in (gate for gate, why in gates.items() if why):
        flags = {
            "--model-path": args.model_path,
            "--data": args.data,
            "--work-dir": args.work_dir / gate,
            "--out-json": out / f"{gate}.json",
            "--server-gpu": server_gpu,
            **({"--sender-gpu": sender_gpu} if gate == "weight_reload" else {}),
        }
        commands[gate] = [SCRIPTS[gate], *(part for flag in flags.items() for part in flag)]
    for schema in schemas:
        result = out / "moe_routing_check" / Path(schema).relative_to(Path(schema).parents[1])
        commands[f"moe_routing_check:{schema}"] = [
            SCRIPTS["moe_routing_check"],
            args.aklr_root / schema,
            result,
        ]
    return {name: [sys.executable, *map(str, command)] for name, command in commands.items()}


def run(commands: dict[str, list[str]], args: argparse.Namespace) -> int:
    ended = []
    # the gates place their own processes; moe_routing_check.py runs on the first card it sees
    card = args.gpus.split(",")[0]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": card, "HIP_VISIBLE_DEVICES": card}
    for name, command in commands.items():
        print(f"[pr-rl-gates] {name}: {shlex.join(command)}", flush=True)
        start = time.time()
        code = subprocess.run(command, env=env if name.startswith("moe_routing_check") else None).returncode
        ended.append({"name": name, "rc": code, "wall_s": round(time.time() - start, 1)})
        print(f"[pr-rl-gates] {name}: exit {code} after {ended[-1]['wall_s']} s", flush=True)
    passed = all(gate["rc"] == 0 for gate in ended)
    write_json(args.out / "pr_rl_gates.json", {"gates": ended, "pass": passed})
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
    sub.add_argument("--out", type=Path, required=True, help="the results' directory")
    sub.add_argument("--model-path", required=True, help="the checkpoint the gates serve")
    sub.add_argument("--data", required=True, help="a jsonl with a 'prompt' field (dapo-math-17k)")
    sub.add_argument("--gpus", required=True, help="the servers' card, the weight sender's")
    sub.add_argument("--work-dir", type=Path, required=True, help="server logs and AKLR's caches")
    args = parser.parse_args(argv)
    files = changed_files(args.aklr_root, args.base)
    gates, schemas = gates_for(args.aklr_root, files), moe_schemas(args.aklr_root, files)
    for gate, why in {**gates, "moe_routing_check": schemas}.items():
        print("\n".join(f"- {gate}: {reason}" for reason in why) or f"- {gate}: not selected", flush=True)
    if args.command == "run":
        return run(gate_commands(gates, schemas, args), args)
    if path := os.environ.get("GITHUB_OUTPUT"):
        with open(path, "a") as output:
            output.write(f"run_gates={'true' if any(gates.values()) or schemas else 'false'}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
