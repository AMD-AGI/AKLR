#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The RL mechanism gates of one AKLR pull request: which of them its changed files call for, and their run.

AKLR's PR CI (.github/workflows/ci.yaml) calls this one script. A pull request that is not a draft and carries
`ci:rl` beside a GPU label (`ci:gpu`, or `ci:gpu-direct` for the local Docker runner) gets the gates its diff
touches. Any other gets none, and `skipped` says why: a draft is never given a GPU.

    run_pr_rl_gates.py plan (--diff-files FILE|- [--aklr-root DIR] | --base REF [--head REF] --aklr-root DIR)
                            [--labels ci:rl,ci:gpu] [--draft [true|false]] [--out plan.json]
    run_pr_rl_gates.py run  (the same selection arguments) --out DIR [--dry-run]
                            --model-path DIR --data JSONL [--g1-model-path DIR] [--gpus 0,1] [--work-dir DIR]
                            [--aiter-mode image|stack|capture] [--measured-dir DIR] [--port N]
                            [--g1-arg=ARG ...] [--g2-arg=ARG ...]

The changed files are --diff-files (one repository-relative path a line, `-` for stdin) or what
`git -C <aklr-root> diff --name-only --no-renames <base>...<head|HEAD>` lists: three dots, so only the pull request's
own commits count, and a rename is its old path and its new one. --labels is a comma-separated list or a JSON
list; without it there are no labels and nothing is selected. With --aklr-root the files' contents are read from
that checkout (it must be at the pull request's head), which the rules marked `content` and the default set of
schemas need; without it only the path rules apply, and `unmatched_note` says so.

    G1  gate_g1_weight_reload.py   aklr/plugins/sglang/weight_epoch.py, hook.py and __init__.py; the package that
                                   holds copies derived from weights (layers/k3_fp8_linear, its code); content: any
                                   aklr/**.py that names the weight-epoch API
    G2  gate_g2_routing_replay.py  aklr/plugins/aiter/provider/fused_moe*/ and topk/; aklr/plugins/sglang/hook.py,
                                   models/moe_blocks.py, models/qwen2_moe/ and layers/moe_topk/; a BF16 fused_moe
                                   schema; content: any aklr/plugins/sglang/**.py that names sglang's router or
                                   the replay's record
    moe_routing_check.py           once for each changed BF16 fused_moe schema (contract fused_moe_bf16, at the one
                                   shape that script is written for); for every committed one when the code of the
                                   provider's fused_moe*/ packages changed; for none when G2 was selected by
                                   sglang-side code alone, which that script never loads

PATH_RULES and CONTENT_RULES below hold each rule with the AKLR code it follows from.

`plan` prints the plan as JSON (--out also writes it) and needs the standard library only:

    {schema, labels, draft, skipped: reason | null,
     gates: {g1: {run, why}, g2: {run, why}, moe_routing_check: {run, schemas, why}}, changed_files, unmatched_note}

`why` lists the rules the diff matched as `<rule>: <path>`, whether or not the pull request is skipped; `run` is
false for every gate of a skipped one. With GITHUB_OUTPUT set it also writes `run_g1`, `run_g2`, `run_g2_moe` (G2
or a moe_routing_check.py run), `moe_schemas` (a JSON list) and `any` there.

`run` makes the same plan and runs what it selects, one gate after another in this process's tree (one pod serves
them all): G1, G2, then moe_routing_check.py once a schema. Each is a subprocess of the gate's own script with its
result under --out (g1_weight_reload.json, g2_routing_replay.json, moe_routing_check/<scenario>/<schema>.json); a
gate that fails does not stop the next. <out>/pr_rl_gates.json holds the plan and each gate's command, exit code,
result path and wall time. --dry-run prints the commands, runs nothing and writes nothing.

What the gates are given:

    --model-path      the checkpoint G1 and G2 serve: the pruned four-layer Qwen3.5-35B-A3B is the one meant
                      (rl_e2e/prune_model.py build --recipe recipes/pruned_models/qwen35_35b_a3b_4layer.yaml). A
                      pruned checkpoint carries its recipe (pruned_model.json), whose runtime.engine_args go to
                      every server as --server-arg=...; a full-size checkpoint has no such file and gets none
    --g1-model-path   another checkpoint for G1 alone: the full-size model
    --gpus            the server's GPU, then G1's weight sender's (default 0,1); moe_routing_check.py runs on the first
    --work-dir        server logs, AKLR's exports and caches (default <out>/work); a node-local disk
    --aiter-mode, --measured-dir, --port   G1's and G2's own arguments of those names, passed when given. The
                      aiter provider (fused_moe*, topk) is only asked under --aiter-mode stack
    --g1-arg=ARG, --g2-arg=ARG   any other argument of one gate, repeated: --g1-arg=--num-prompts --g1-arg=8

The gates run in this process's environment: AKLR's checkout importable with its entry points, in the Miles image.
A gate that hangs is the job's timeout to end. Exit 0 when every selected gate passed or none was selected, 1 when
a selected gate failed, 2 when the plan could not be made or a selected gate lacks an argument.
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
from collections.abc import Callable
from pathlib import Path

GATES = Path(__file__).resolve().parent
BENCHMARKS = Path(__file__).resolve().parents[2]
if str(BENCHMARKS) not in sys.path:  # started by its path, as in a pod: benchmarks/ holds the packages
    sys.path.insert(0, str(BENCHMARKS))
from rl_e2e.gates.gate_common import write_json

SCHEMA = "pr_rl_gates/plan/1"
RUN_SCHEMA = "pr_rl_gates/run/1"
RL_LABEL = "ci:rl"
GPU_LABELS = ("ci:gpu", "ci:gpu-direct")  # SaFE, or Docker on the runner: ci.yaml gives a GPU for either
# the gates' own scripts; a test puts stand-ins here
SCRIPTS = {
    "g1": GATES / "gate_g1_weight_reload.py",
    "g2": GATES / "gate_g2_routing_replay.py",
    "moe_routing_check": GATES / "moe_routing_check.py",
}
RESULTS = {"g1": "g1_weight_reload.json", "g2": "g2_routing_replay.json"}

# (gate, rule, the paths it matches). Paths are AKLR's, relative to its root; line numbers are of c85915889.
PATH_RULES: tuple[tuple[str, str, re.Pattern], ...] = (
    # The weight epoch itself: the routes around sglang's WeightUpdater that count an update, run the callbacks and
    # check that every parameter kept its memory and its weight_loader (weight_epoch.py:80-108, 111-140).
    ("g1", "weight_epoch", re.compile(r"aklr/plugins/sglang/weight_epoch\.py")),
    # sglang_route and the version policy every route is hooked by: MILES_BY_RELEASE (hook.py:40-47) decides which
    # routes the Miles image serves through, the weight epoch's among them (weight_epoch.py:44). G2 reads the same
    # decision: an exact release does not match Miles's development build, which is why select_experts is not
    # hooked there (aklr/plugins/README.md:417), and G2's third check fails if it is.
    ("g1", "sglang_hook", re.compile(r"aklr/plugins/sglang/hook\.py")),
    ("g2", "sglang_hook", re.compile(r"aklr/plugins/sglang/hook\.py")),
    # The plugin's entry point: it imports the routes' modules and weight_epoch (__init__.py:53-61) and installs
    # the hook (:69). Without that import no epoch is logged.
    ("g1", "sglang_plugin_init", re.compile(r"aklr/plugins/sglang/__init__\.py")),
    # The one package of c85915889 that holds copies derived from weights: Kimi-K3's fp8 and MXFP8 projections
    # (layers/k3_fp8_linear/api.py:250-256 `attach`). It registers no callback and makes sglang reject online
    # updates instead (:68-73, :376-377 `_derived_weight_cache_error`; aklr/plugins/README.md:415). Its code, old
    # or new, not its schemas. No module registers on_weight_epoch_change yet: the content rule below finds the
    # first that does, wherever it is.
    ("g1", "derived_weight_copy", re.compile(r"aklr/plugins/sglang/layers/k3_fp8_linear/(?!impls/).+")),
    # aiter's fused MoE as AKLR's provider serves it, and the packages named after it (fused_moe_bf16): the
    # selector that takes aiter's call, routed experts included, to an op (fused_moe/selector.py:27-166, the BF16
    # branch :125-146 and :305-347), and the BF16 contract, reference and kernels Qwen3.5-35B-A3B's experts are
    # served by (fused_moe_bf16/contract.py:40-47). The replay leaves the router to sglang and these compute on
    # what it routed.
    ("g2", "fused_moe_provider", re.compile(r"aklr/plugins/aiter/provider/fused_moe[^/]*/.+")),
    # aiter's MoE routing as the provider serves it (topk/selector.py:16-49 and :77-111, `topk_gating` and
    # `biased_grouped_topk`): experts picked by an AKLR kernel are what the replay would record.
    ("g2", "aiter_topk_provider", re.compile(r"aklr/plugins/aiter/provider/topk/.+")),
    # runtime_falls_back (models/moe_blocks.py:28-56): `enable_return_routed_experts` (:53) keeps every MoE block
    # route on sglang's own router while the replay is on.
    ("g2", "moe_blocks", re.compile(r"aklr/plugins/sglang/models/moe_blocks\.py")),
    # The block Qwen3.5 uses, whose two routes G2 holds to "not served" (gate_g2_routing_replay.py MOE_BLOCK_ROUTES;
    # models/qwen2_moe/api.py:101-104 and :140-143, falling back at :116 and :155).
    ("g2", "qwen2_moe_block", re.compile(r"aklr/plugins/sglang/models/qwen2_moe/.+")),
    # The route of sglang's select_experts, which hands sglang's capturer the routed experts itself
    # (layers/moe_topk/api.py:34 and :78) and steps aside with the block routes (:88).
    ("g2", "moe_topk", re.compile(r"aklr/plugins/sglang/layers/moe_topk/.+")),
)
# (gate, rule, the files read, what their text names): only with --aklr-root, and only for a file that no path rule
# of the same gate matched.
CONTENT_RULES: tuple[tuple[str, str, re.Pattern, re.Pattern], ...] = (
    # A module that registers a weight-epoch callback, reads the epoch, rejects online updates for its copies or
    # touches a parameter's weight_loader (weight_epoch.py:50-59 and :29-31). Tests and documents are not read.
    (
        "g1",
        "weight_epoch_api",
        re.compile(r"aklr/.+\.py"),
        re.compile(r"\b(?:on_weight_epoch_change|weight_epoch|_derived_weight_cache_error|weight_loader)\b"),
    ),  # fmt: skip
    # A route of sglang's router, or code that reads the replay's switch or writes its record, in any package: the
    # other models' routers and a monokernel's glue (monokernels/deepseek_v4_pro/glue/gate.py:43-82). The vLLM
    # plugin's routers are not read: G2 starts sglang servers.
    (
        "g2",
        "routing_replay_api",
        re.compile(r"aklr/plugins/sglang/.+\.py"),
        re.compile(r"select_experts|return_routed_experts|capture_routed_experts"),
    ),  # fmt: skip
)

# A schema file: <op package>/impls/<kernel language>/<scenario>/<digest>.json; the scenario directory is the
# schema's `name`, which starts with the op's name in the aiter provider.
SCHEMA_FILE = re.compile(r"aklr/plugins/(?P<package>.+)/impls/[^/]+/(?P<scenario>[^/]+)/[^/]+\.json")
BF16_OP = (
    "fused_moe_bf16"  # the contract `fused_moe_bf16@<version>`; fused_moe's own schemas hold fp4 experts
)
# The code of the provider's fused_moe packages: the selector decides which calls (masks, padded rows) reach a
# kernel, and fused_moe_bf16's reference is what moe_routing_check.py judges a kernel against.
PROVIDER_CODE = re.compile(r"aklr/plugins/aiter/provider/fused_moe[^/]*/(?!impls/).+")
PROVIDER_SCHEMAS = f"aklr/plugins/aiter/provider/*/impls/*/{BF16_OP}_*/*.json"
# The one shape moe_routing_check.py builds its tensors at (its D, INTER, E, TOPK); a test holds the two together.
MOE_CHECK_SHAPE = {"model_dim": 2048, "inter_dim": 512, "n_experts": 256, "topk": 8}


class PlanError(ValueError):
    """The plan cannot be made, or a gate it selects cannot be started: the message says what is missing."""


def parse_labels(text: str) -> list[str]:
    """--labels as a comma-separated list, or the JSON list a workflow's toJSON(labels.*.name) gives."""
    text = text.strip()
    names = json.loads(text) if text.startswith("[") else text.split(",")
    return sorted({str(name).strip() for name in names if str(name).strip()})


def skip_reason(labels: list[str], draft: bool) -> str | None:
    """Why the pull request gets no gate, or None when it gets what its diff selects."""
    if draft:
        return "a draft pull request is given no GPU work"
    missing = [RL_LABEL] if RL_LABEL not in labels else []
    if not any(label in labels for label in GPU_LABELS):
        missing.append(GPU_LABELS[0])
    if missing:
        return (
            f"not labelled {' and '.join(missing)}: the RL gates run with {RL_LABEL} and a GPU label "
            f"({' or '.join(GPU_LABELS)})"
        )
    return None


def changed_files(args: argparse.Namespace) -> list[str]:
    """The pull request's changed paths, each once, in the order given."""
    if args.diff_files is not None:
        text = sys.stdin.read() if args.diff_files == "-" else Path(args.diff_files).read_text()
        paths = [line.strip().removeprefix("./") for line in text.splitlines()]
    else:
        # --no-renames: a rename is its old path deleted and its new one added, so a rule sees both sides
        cmd = ["git", "-C", str(args.aklr_root), "diff", "--name-only", "--no-renames", "-z",
               f"{args.base}...{args.head or 'HEAD'}"]  # fmt: skip
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0:
            raise PlanError(f"{' '.join(cmd)} exited {done.returncode}: {done.stderr.strip()[:500]}")
        paths = done.stdout.split("\0")
    return list(dict.fromkeys(path for path in paths if path))


def is_bf16_fused_moe_schema(path: str, read: Callable[[str], str | None]) -> bool:
    """Whether a path is a schema of the BF16 fused MoE contract. Its `contract_id` says so where the file can be
    read; else its path does (the fused_moe_bf16 package, or a scenario named after the op)."""
    found = SCHEMA_FILE.fullmatch(path)
    if not found or "fused_moe" not in path:
        return False
    by_path = found["package"].rsplit("/", 1)[-1] == BF16_OP or found["scenario"].startswith(f"{BF16_OP}_")
    text = read(path)
    if text is None:
        return by_path
    try:
        return str(json.loads(text)["contract_id"]).split("@")[0] == BF16_OP
    except (ValueError, KeyError, TypeError):
        return by_path  # a file that does not parse is still handed to the check, which fails on it


def other_shape(path: str, text: str | None) -> dict[str, int]:
    """The constant axes of a BF16 fused_moe schema that are not the ones moe_routing_check.py is written for:
    from the schema's `axes` where it can be read, else from its scenario's name. Empty when the check can run."""
    scenario = SCHEMA_FILE.fullmatch(path)["scenario"]
    shape = {
        name: int(found[1])
        for name in MOE_CHECK_SHAPE
        if (found := re.search(rf"(?:^|_){name}(\d+)", scenario))
    }
    try:
        axes = json.loads(text or "{}").get("axes") or {}
        shape.update(
            {name: int(axes[name]["value"]) for name in MOE_CHECK_SHAPE if "value" in axes.get(name, {})}
        )
    except (ValueError, TypeError, AttributeError):
        pass
    return {name: value for name, value in shape.items() if value != MOE_CHECK_SHAPE[name]}


def moe_schemas(
    files: list[str], changed: list[str], read: Callable[[str], str | None], root: Path | None, g2: bool
) -> tuple[list[str], list[str]]:
    """The schemas moe_routing_check.py is run on, and why each is or is not among them. `changed` are the BF16
    fused_moe schemas among the changed files."""
    why, wanted = [], dict.fromkeys(changed, "changed BF16 fused_moe schema")
    code = [path for path in files if PROVIDER_CODE.fullmatch(path)]
    if code and root is not None:
        # every committed kernel is checked again: the selector decides which routings reach it, and the reference
        # is what the check holds it to
        for file in sorted(root.glob(PROVIDER_SCHEMAS)):
            path = file.relative_to(root).as_posix()
            if is_bf16_fused_moe_schema(path, read):
                wanted.setdefault(
                    path, f"committed BF16 fused_moe schema, the provider's code changed ({code[0]})"
                )
    elif code:
        why.append(f"the provider's code changed ({code[0]}), but its committed BF16 schemas are not listed "
                   "without --aklr-root")  # fmt: skip
    schemas = []
    for path, reason in sorted(wanted.items()):
        differs = other_shape(path, read(path))
        if root is not None and not (root / path).is_file():
            why.append(f"not checked, it is not in the checkout (deleted, or renamed away): {path}")
        elif differs:
            why.append(f"not checked, moe_routing_check.py is written for {MOE_CHECK_SHAPE} and this schema has "
                       f"{differs}: {path}")  # fmt: skip
        else:
            schemas.append(path)
            why.append(f"{reason}: {path}")
    if g2 and not wanted and not code:
        # moe_routing_check.py loads a schema's kernel, fused_moe_bf16's reference and aiter: nothing of sglang's
        why.append("no BF16 fused_moe schema and no code of the provider's fused_moe packages changed: G2 was "
                   "selected by code moe_routing_check.py does not load")  # fmt: skip
    return schemas, why


def build_plan(files: list[str], *, labels: list[str], draft: bool, root: Path | None) -> dict:
    """The plan of a pull request: the rules its changed files match, and what runs for them."""
    if root is not None and not root.is_dir():
        raise PlanError(f"--aklr-root {root} is not a directory")

    def read(path: str) -> str | None:
        file = None if root is None else root / path
        return file.read_text(errors="replace") if file is not None and file.is_file() else None

    why: dict[str, dict[str, str]] = {"g1": {}, "g2": {}}
    bf16 = [path for path in files if is_bf16_fused_moe_schema(path, read)]
    for path in files:
        for gate, rule, pattern in PATH_RULES:
            if pattern.fullmatch(path):
                why[gate].setdefault(path, rule)
        if path in bf16:
            why["g2"].setdefault(path, "bf16_fused_moe_schema")
        for gate, rule, pattern, names in CONTENT_RULES:
            if path not in why[gate] and pattern.fullmatch(path) and names.search(read(path) or ""):
                why[gate][path] = f"{rule} (content)"
    skipped = skip_reason(labels, draft)
    schemas, moe_why = moe_schemas(files, bf16, read, root, bool(why["g2"]))
    unmatched = [path for path in files if path not in why["g1"] and path not in why["g2"]]
    notes = []
    if unmatched:
        notes.append(f"{len(unmatched)} of {len(files)} changed files match no RL gate rule "
                     f"(the first: {', '.join(unmatched[:3])})")  # fmt: skip
    if not files:
        notes.append("no changed files")
    if root is None:
        notes.append("without --aklr-root no file was read: the content rules were not applied")
    return {
        "schema": SCHEMA,
        "labels": labels,
        "draft": draft,
        "skipped": skipped,
        "gates": {
            **{gate: {"run": bool(why[gate]) and skipped is None,
                      "why": [f"{rule}: {path}" for path, rule in why[gate].items()]} for gate in ("g1", "g2")},
            "moe_routing_check": {"run": bool(schemas) and skipped is None,
                                  "schemas": schemas if skipped is None else [], "why": moe_why},
        },
        "changed_files": len(files),
        "unmatched_note": "; ".join(notes) or None,
    }  # fmt: skip


def write_outputs(plan: dict) -> None:
    """What a workflow reads of the plan (as rl_e2e/plan.py writes its own): which gates run, and the schemas."""
    gates = plan["gates"]
    lines = [
        f"run_g1={str(gates['g1']['run']).lower()}",
        f"run_g2={str(gates['g2']['run']).lower()}",
        f"run_g2_moe={str(gates['g2']['run'] or gates['moe_routing_check']['run']).lower()}",
        f"moe_schemas={json.dumps(gates['moe_routing_check']['schemas'], separators=(',', ':'))}",
        f"any={str(any(gate['run'] for gate in gates.values())).lower()}",
    ]
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            output.write("\n".join(lines) + "\n")


def engine_args(model: str) -> list[str]:
    """The servers' arguments a pruned checkpoint's recipe names (runtime.engine_args: the four-layer Qwen3.5's
    state pool at the full model's size), as the gates take them. A full-size checkpoint has no recipe and none."""
    provenance = Path(model) / "pruned_model.json"
    if not provenance.is_file():
        return []
    runtime = (json.loads(provenance.read_text()).get("recipe") or {}).get("runtime") or {}
    return [f"--server-arg={arg}" for arg in runtime.get("engine_args") or ()]


def gate_steps(plan: dict, args: argparse.Namespace) -> list[dict]:
    """Each selected gate's command, in the order they run: {name, cmd, env, out}. `env` is what the command gets
    beside this process's environment."""
    gates, out = plan["gates"], args.out.resolve()
    work = (args.work_dir or args.out / "work").resolve()
    gpus = [gpu for gpu in args.gpus.split(",") if gpu]
    models = {"g1": args.g1_model_path or args.model_path, "g2": args.model_path}
    extra = {"g1": args.g1_arg, "g2": args.g2_arg}
    servers = [name for name in ("g1", "g2") if gates[name]["run"]]
    schemas = gates["moe_routing_check"]["schemas"]
    missing = [f"--model-path (or --g1-model-path), for {name}" for name in servers if not models[name]]
    if servers and not args.data:
        missing.append(f"--data, for {' and '.join(servers)}")
    if len(gpus) < (2 if "g1" in servers else 1 if servers or schemas else 0):
        missing.append("--gpus a,b: G1 needs a server's GPU and its weight sender's, the others one")
    if schemas and args.aklr_root is None:
        missing.append("--aklr-root, where moe_routing_check.py reads its schemas")
    if missing:
        raise PlanError("the selected gates need " + "; ".join(missing))
    shared = [*(["--port", str(args.port)] if args.port else []),
              *(["--aiter-mode", args.aiter_mode] if args.aiter_mode else []),
              *(["--measured-dir", args.measured_dir] if args.measured_dir else [])]  # fmt: skip
    steps = []
    for name in servers:
        result = out / RESULTS[name]
        steps.append({
            "name": name,
            "cmd": [sys.executable, str(SCRIPTS[name]), "--model-path", models[name], "--data", args.data,
                    "--work-dir", str(work / name), "--out-json", str(result), "--server-gpu", gpus[0],
                    *(["--sender-gpu", gpus[1]] if name == "g1" else []), *shared, *engine_args(models[name]),
                    *extra[name]],
            "env": {},
            "out": str(result),
        })  # fmt: skip
    for schema in schemas:
        result = out / "moe_routing_check" / Path(schema).parent.name / Path(schema).name
        steps.append({
            "name": f"moe_routing_check:{schema}",
            "cmd": [sys.executable, str(SCRIPTS["moe_routing_check"]), str(args.aklr_root.resolve() / schema),
                    str(result)],
            # the check runs on the device torch calls `cuda`: the server's GPU, which no gate holds by then
            "env": {"CUDA_VISIBLE_DEVICES": gpus[0], "HIP_VISIBLE_DEVICES": gpus[0]},
            "out": str(result),
        })  # fmt: skip
    return steps


def run(plan: dict, args: argparse.Namespace) -> int:
    """Run the plan's gates one after another; 0 when all passed or none was selected, 1 when one failed."""
    steps = gate_steps(plan, args)
    if plan["skipped"]:
        print(f"[pr-rl-gates] skipped: {plan['skipped']}", flush=True)
    elif not steps:
        print(f"[pr-rl-gates] no gate selected: {plan['unmatched_note']}", flush=True)
    if not args.dry_run:
        import resource

        # as the repo's shell entries do with `ulimit -c 0`: a GPU process that crashes writes a core of 100 GB
        resource.setrlimit(resource.RLIMIT_CORE, (0, resource.getrlimit(resource.RLIMIT_CORE)[1]))
    for step in steps:
        line = shlex.join([*(f"{name}={value}" for name, value in step["env"].items()), *step["cmd"]])
        print(f"[pr-rl-gates] {step['name']}: {line}", flush=True)
        if args.dry_run:
            continue
        result = Path(step["out"])
        result.parent.mkdir(parents=True, exist_ok=True)
        result.unlink(missing_ok=True)  # a result left by an earlier run is not this one's
        start = time.time()
        try:
            step["rc"] = subprocess.run(step["cmd"], env={**os.environ, **step["env"]}).returncode
        except (
            OSError
        ) as error:  # the command could not be started: a failure of this gate, not of the others
            step["rc"], step["error"] = 127, repr(error)
        step["wall_s"] = round(time.time() - start, 1)
        print(f"[pr-rl-gates] {step['name']}: exit {step['rc']} after {step['wall_s']} s", flush=True)
    if args.dry_run:
        return 0
    passed = all(step["rc"] == 0 for step in steps)
    write_json(
        args.out / "pr_rl_gates.json", {"schema": RUN_SCHEMA, "plan": plan, "gates": steps, "pass": passed}
    )
    print(json.dumps({"pr_rl_gates": str(args.out / "pr_rl_gates.json"), "pass": passed, "skipped": plan["skipped"],
                      "gates": {step["name"]: step["rc"] for step in steps}}))  # fmt: skip
    return 0 if passed else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run"):
        sub = commands.add_parser(
            name, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
        )
        diff = sub.add_mutually_exclusive_group(required=True)
        diff.add_argument("--diff-files", help="the changed paths, one a line; - reads stdin")
        diff.add_argument(
            "--base", help="the pull request's base: the changed paths are git's, <base>...<head>"
        )
        sub.add_argument("--head", help="with --base: the pull request's head (default HEAD)")
        sub.add_argument("--aklr-root", type=Path, help="AKLR's checkout at the pull request's head")
        sub.add_argument("--labels", default="", help="the pull request's labels: a,b or a JSON list")
        sub.add_argument("--draft", nargs="?", const="true", default="false", type=str.lower,
                         choices=("true", "false"), help="the pull request is a draft")  # fmt: skip
        if name == "plan":
            sub.add_argument("--out", type=Path, help="also write the plan to this file")
            continue
        sub.add_argument("--out", type=Path, required=True, help="the directory of the gates' results")
        sub.add_argument("--dry-run", action="store_true", help="print the commands and run nothing")
        sub.add_argument("--model-path", help="the checkpoint of G1 and G2: the pruned four-layer model")
        sub.add_argument("--g1-model-path", help="another checkpoint for G1: the full-size model")
        sub.add_argument(
            "--data", help="G1's and G2's prompts: a jsonl with a 'prompt' field (dapo-math-17k)"
        )
        sub.add_argument("--gpus", default="0,1", help="the server's GPU, then G1's weight sender's")
        sub.add_argument(
            "--work-dir", type=Path, help="server logs, AKLR's exports and caches (default <out>/work)"
        )
        sub.add_argument(
            "--aiter-mode", choices=("image", "stack", "capture"), help="G1's and G2's --aiter-mode"
        )
        sub.add_argument("--measured-dir", help="G1's and G2's --measured-dir")
        sub.add_argument("--port", type=int, help="G1's and G2's --port")
        sub.add_argument(
            "--g1-arg", action="append", default=[], metavar="ARG", help="a further argument of G1"
        )
        sub.add_argument(
            "--g2-arg", action="append", default=[], metavar="ARG", help="a further argument of G2"
        )
    args = parser.parse_args(argv)
    if args.base and args.aklr_root is None:
        parser.error("--base needs --aklr-root, the checkout git reads the diff from")
    if args.head and not args.base:
        parser.error("--head goes with --base")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        plan = build_plan(changed_files(args), labels=parse_labels(args.labels), draft=args.draft == "true",
                          root=args.aklr_root)  # fmt: skip
        if args.command == "run":
            return run(plan, args)
        if args.out:
            write_json(args.out, plan)
        write_outputs(plan)
        print(json.dumps(plan, indent=2))
        return 0
    except (PlanError, OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
