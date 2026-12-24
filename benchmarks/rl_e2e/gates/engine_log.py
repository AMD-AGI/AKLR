# SPDX-License-Identifier: MIT
"""What the rollout engines of an AKLR-on Miles run logged: whether they started with AKLR as they should, counted
every weight update and left the routing replay alone, and which operators they served.

The process that runs an engine's model, its scheduler, logs one line once sglang applied AKLR's hooks:

    aklr applied N sglang hooks on sglang <version>; pid=<pid> aiter_asks_aklr=<true|false> targets=<route>,...

The run has one log. A line is told apart by the pid in it, since Ray's actor prefix is missing behind a progress bar.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from utils.files import read_json

from rl_e2e.gates.gate_common import MOE_BLOCK_ROUTES, OP, SELECT_EXPERTS
from rl_e2e.gates.verify_bench_contract import impls_directory, kernel_hash, parse_schema

APPLIED = re.compile(
    r"aklr applied \d+ sglang hooks on sglang \S+; pid=(\d+) aiter_asks_aklr=(\w+) targets=(\S*)"
)
EPOCH = re.compile(
    r"PID(\d+)\] aklr weight epoch (\d+) \(\w+\): \d+ callbacks, weight_loader on (\d+) of \d+ parameters"
)
# what sglang and AKLR log when the plugin did not load or its hooks did not all apply
FATAL = re.compile(
    r"Failed to load plugin aklr from group sglang\.srt\.plugins|Failed to execute general plugin: aklr"
    r"|Failed to apply hooks to \S+|aklr: the sglang plugin cannot start"
    r"|aklr: sglang did not apply the hooks of \S+"
)
_UPDATER = "sglang.srt.model_executor.model_runner_components.weight_updater.WeightUpdater"
# the routes audited on sglang-miles for a Qwen3.5 rollout engine (tests/plugins/sglang/test_miles_compat.py)
REQUIRED_ROUTES = (
    f"{_UPDATER}.end_weight_update",
    f"{_UPDATER}.update_weights_from_disk",
    f"{_UPDATER}.update_weights_from_ipc",
    "sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward",
    "sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet._forward_input_proj",
    "sglang.srt.models.qwen3_5.Qwen3_5AttentionDecoderLayer.self_attention",
    *MOE_BLOCK_ROUTES,
)
# the ops that serve a whole MoE block, router included (aklr/plugins/sglang/models/qwen2_moe/contract.py)
MOE_BLOCK_CONTRACTS = re.compile(r"(qwen2_moe_\w*router\w*|qwen2_moe_mxfp4_moe)@.*")
MIN_SPEEDUP = 1.05  # AKLR_MIN_SPEEDUP's default
RECIPE = "benchmarks/rl_e2e/recipes/rl_e2e.yaml"


def read_schedulers(log: str) -> dict[int, dict]:
    """The schedulers that confirmed their hooks, by pid: the routes they serve through, whether aiter asks AKLR, their
    distinct dispatches, and their weight epochs, each with the parameters that keep a weight_loader."""
    schedulers = {
        int(pid): {"routes": routes.split(","), "asks_aklr": asks == "true", "ops": [], "epochs": []}
        for pid, asks, routes in APPLIED.findall(log)
    }
    for pid, *dispatch in OP.findall(log):
        if int(pid) in schedulers:
            schedulers[int(pid)]["ops"].append(tuple(dispatch))
    for pid, epoch, loaders in EPOCH.findall(log):
        if int(pid) in schedulers:
            schedulers[int(pid)]["epochs"].append((int(epoch), int(loaders)))
    return dict(sorted(schedulers.items()))


def start_problems(log: str, schedulers: dict[int, dict], engines: int) -> list[str]:
    """What did not start as it should: an engine whose scheduler confirmed no hooks or lacks a route, an aiter that
    does not ask AKLR, a scheduler without the op trace the later checks read."""
    problems = sorted(set(FATAL.findall(log)))
    if len(schedulers) != engines:
        problems.append(f"{len(schedulers)} schedulers confirmed their hooks, {engines} expected")
    for pid, scheduler in schedulers.items():
        if missing := [route for route in REQUIRED_ROUTES if route not in scheduler["routes"]]:
            problems.append(f"the scheduler {pid} did not hook {', '.join(missing)}")
        if not scheduler["asks_aklr"]:
            problems.append(f"aiter does not ask AKLR in the scheduler {pid}")
        if not scheduler["ops"]:
            problems.append(f"the scheduler {pid} logged no [aklr op] line: it was not traced")
    return problems


def epoch_problems(schedulers: dict[int, dict], updates: int) -> list[str]:
    """Every scheduler counts the epochs 1..updates, each once and in order, and the parameters keep their
    weight_loader through all of them."""
    problems = []
    for pid, scheduler in schedulers.items():
        logged = [epoch for epoch, _ in scheduler["epochs"]]
        if logged != list(range(1, updates + 1)):
            problems.append(f"the scheduler {pid} logged the weight epochs {logged}, expected 1..{updates}")
    loaders = {count for scheduler in schedulers.values() for _, count in scheduler["epochs"]}
    if len(loaders) > 1 or 0 in loaders:
        problems.append(
            f"the parameters with a weight_loader are not the same at every update: {sorted(loaders)}"
        )
    return problems


def replay_problems(schedulers: dict[int, dict]) -> list[str]:
    """sglang records each MoE layer's experts inside select_experts and the trainer replays them: with the routing
    replay on, AKLR may neither hook select_experts nor serve a whole MoE block."""
    problems = [
        f"select_experts is hooked in the scheduler {pid}"
        for pid, scheduler in schedulers.items()
        if SELECT_EXPERTS in scheduler["routes"]
    ]
    blocks = {
        f"{contract} by {kernel}"
        for scheduler in schedulers.values()
        for contract, _scenario, _point, result, kernel, _reason in scheduler["ops"]
        if result == "served" and MOE_BLOCK_CONTRACTS.fullmatch(contract)
    }
    return problems + [f"a whole MoE block was served: {block}" for block in sorted(blocks)]


# ------------------------------------------------------------------ what the recipe registers


def expected_targets(aklr_root: Path, registered: list[str], measured_dir: str = "") -> list[dict]:
    """The registered schema files as `[aklr op]` lines name them, and whether dispatch serves a workload of each:
    accuracy passed and a speedup of at least MIN_SPEEDUP, read from the file's copy in measured_dir where it has one."""
    # a kernel is built once and traced under the name of the first schema it was built for: any that holds it
    names: dict[str, set[str]] = {}
    for impls in {impls_directory(path) for path in registered}:
        for file in (aklr_root / impls).glob("*/*/*.json"):
            if (held := parse_schema(file.read_text())) is not None:
                own = kernel_hash(held["kernel"])
                names.setdefault(own, set()).add(f"{held['kernel']['language']}:{held['name']}:{own[:12]}")
    targets = []
    for path in registered:
        if (schema := parse_schema((aklr_root / path).read_text())) is None:
            raise ValueError(f"{path} holds no kernel")
        kernels = sorted(names[kernel_hash(schema["kernel"])])
        if measured_dir and (measured := Path(measured_dir, path)).is_file():
            schema = read_json(measured)
        targets.append(
            {
                "contract": schema["contract_id"],
                "scenario": schema["name"],  # it names every fixed size
                "kernels": kernels,
                "qualified": any(
                    workload.get("accuracy") == "passed" and (workload.get("speedup") or 0) >= MIN_SPEEDUP
                    for workload in schema["workloads"]
                ),
            }
        )
    return targets


def why_not_served(target: dict, ops: list[tuple]) -> str | None:
    """None where a scheduler's dispatches show the target's own kernel serving, at any point: the row counts are
    sglang's choice, and a point can name the size of the node's KV pool. Else what they show of its scenario."""
    here = [op[3:] for op in ops if op[:2] == (target["contract"], target["scenario"])]
    if any(result == "served" and kernel in target["kernels"] for result, kernel, _reason in here):
        return None
    logged = sorted({f"{result} (kernel {kernel}, {reason})" for result, kernel, reason in here})
    return f"logged {'; '.join(logged)}" if logged else "logged nothing of it"


def judge_served(schedulers: dict[int, dict], model: str, aklr_root: Path, measured_dir: str = "") -> dict:
    """What the schedulers served against the model's `expect_served` in the recipe of the checkout they ran: a commit
    under test registers its own kernels, which the plan's commit need not hold. measured_dir is AKLR_MEASURED_DIR.

    SERVED                every scheduler served with the kernel of every registered file that qualifies
    PARTIAL               a scheduler did not serve with one of them
    NO_TARGET_SERVED      no scheduler served with any of them
    NOTHING_QUALIFIED     none of the files qualifies any more: the registration must be renewed
    UNREGISTERED_SERVED   a contract that is not registered was served: register it, so that it is held to it
    NOT_JUDGED            no scheduler to look in, or the registration does not read against the checkout"""
    if not schedulers:
        return {"state": "NOT_JUDGED", "problems": ["no scheduler confirmed its hooks"]}
    try:
        recipe = yaml.safe_load((aklr_root / RECIPE).read_text())
        registered = recipe["models"][model]["daily"]["expect_served"]
        targets = expected_targets(aklr_root, registered, measured_dir)
    except (OSError, ValueError, KeyError) as error:
        why = f"the registration does not read against the checkout: {type(error).__name__}: {error}"
        return {"state": "NOT_JUDGED", "problems": [why]}
    qualified = [target for target in targets if target["qualified"]]
    if not qualified:
        return {"state": "NOTHING_QUALIFIED", "problems": sorted(registered)}
    missed = [
        f"{target['contract']} {target['kernels'][0]}: the scheduler {pid} {why}"
        for target in qualified
        for pid, scheduler in schedulers.items()
        if (why := why_not_served(target, scheduler["ops"])) is not None
    ]
    if len(missed) == len(qualified) * len(schedulers):
        return {"state": "NO_TARGET_SERVED", "problems": missed}
    served = {
        contract for s in schedulers.values() for contract, _, _, result, *_ in s["ops"] if result == "served"
    }
    if unregistered := sorted(served - {target["contract"] for target in targets}):
        return {"state": "UNREGISTERED_SERVED", "problems": unregistered}
    return {"state": "PARTIAL" if missed else "SERVED", "problems": missed}
