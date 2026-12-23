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

from rl_e2e.gates.gate_common import MOE_BLOCK_ROUTES, OP, SELECT_EXPERTS
from rl_e2e.gates.verify_bench_contract import impls_directory, kernel_hash, parse_schema, workload_key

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


def expected_targets(aklr_root: Path, registered: list[dict]) -> list[dict]:
    """The registered workloads as `[aklr op]` lines name them, and whether the checkout qualifies each: accuracy
    passed and a speedup of at least MIN_SPEEDUP, which is what dispatch serves."""
    targets = []
    for entry in registered:
        path = entry["schema"]
        if (schema := parse_schema((aklr_root / path).read_text())) is None:
            raise ValueError(f"{path} holds no kernel")
        # a kernel is built once and traced under the name of the first schema it was built for: any that holds it
        own, kernels = kernel_hash(schema["kernel"]), set()
        for other in (aklr_root / impls_directory(path)).glob("*/*/*.json"):
            held = parse_schema(other.read_text())
            if held is not None and kernel_hash(held["kernel"]) == own:
                kernels.add(f"{held['kernel']['language']}:{held['name']}:{own[:12]}")
        workloads = {workload_key(w["axes"]): w for w in schema["workloads"]}
        for key in entry["workloads"]:
            if key not in workloads:
                raise ValueError(f"{path} has no workload {key}")
            speedup = workloads[key].get("speedup") or 0
            targets.append(
                {
                    "contract": schema["contract_id"],
                    "scenario": schema["name"],  # it names every fixed size
                    "workload": key,
                    "kernels": sorted(kernels),
                    "qualified": workloads[key].get("accuracy") == "passed" and speedup >= MIN_SPEEDUP,
                }
            )
    return targets


def why_not_served(target: dict, ops: list[tuple]) -> str | None:
    """None where a scheduler's dispatches show the target served by its own kernel; else what they show at its
    point."""
    named, sizes = (target["contract"], target["scenario"]), set(target["workload"].split(","))
    here = [op[3:] for op in ops if op[:2] == named and sizes <= set(op[2].split(","))]
    if any(result == "served" and kernel in target["kernels"] for result, kernel, _reason in here):
        return None
    logged = sorted({f"{result} (kernel {kernel}, {reason})" for result, kernel, reason in here})
    return f"logged {'; '.join(logged)}" if logged else "logged nothing at its point"


def judge_served(schedulers: dict[int, dict], registered: list[dict], aklr_root: Path) -> dict:
    """What the schedulers served against the recipe's `expect_served`: schema files of the checkout and workloads of
    them.

    SERVED                every scheduler served every registered workload the checkout qualifies
    PARTIAL               a scheduler missed one of them
    NO_TARGET_SERVED      no scheduler served any of them
    NOTHING_QUALIFIED     the checkout qualifies none of them any more: the registration must be renewed
    UNREGISTERED_SERVED   a contract that is not registered was served: register it, so that it is held to it
    NOT_JUDGED            no scheduler to look in, or the registration does not read against the checkout"""
    if not schedulers:
        return {"state": "NOT_JUDGED", "problems": ["no scheduler confirmed its hooks"]}
    try:
        targets = expected_targets(aklr_root, registered)
    except (OSError, ValueError, KeyError) as error:
        why = f"the registration does not read against the checkout: {type(error).__name__}: {error}"
        return {"state": "NOT_JUDGED", "problems": [why]}
    qualified = [target for target in targets if target["qualified"]]
    if not qualified:
        return {"state": "NOTHING_QUALIFIED", "problems": sorted({entry["schema"] for entry in registered})}
    missed = [
        f"{target['contract']} {target['workload']}: the scheduler {pid} {why}"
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
