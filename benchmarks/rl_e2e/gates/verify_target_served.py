# SPDX-License-Identifier: MIT
"""Did every rollout engine's scheduler start with AKLR as it should, by a Miles run's one log?

A rollout engine is three processes that each load AKLR's plugin: the engine, the scheduler, which runs the model,
and the detokenizer. Only the scheduler's lines say what the model ran. A line is a process's by the pid in it (Ray's
actor prefix is missing behind a progress bar), and counts only after that pid's line

    aklr applied M/N sglang hooks on sglang <version>; role=<role> pid=<pid> targets=<target>,...

`verify` is the startup guard of the daily run and of the pruned smoke. With AKLR on: as many schedulers as engines,
every process hooked all it registered and every required route, and the scheduler's `aklr aiter_provider status`
line says aiter asks AKLR (aiter_mode `stack`) or no process logged one (`image`). With AKLR off: no line of AKLR.
`judge_target` answers for one point: whether a scheduler's `[aklr op]` lines show it served by its own kernel.
"""

from __future__ import annotations

import re

from rl_e2e.gates.gate_common import EPOCH, HOOKS, MOE_BLOCK_ROUTES, OP, PLUGIN, SELECT_EXPERTS

APPLIED = re.compile(
    r"aklr applied (?P<applied>\d+)/(?P<registered>\d+) sglang hooks on sglang (?P<version>\S+); "
    r"role=(?P<role>\S+) pid=(?P<pid>\d+) targets=(?P<targets>\S*)"
)
PROVIDER = re.compile(
    r"aklr aiter_provider status; role=(?P<role>\S+) pid=(?P<pid>\d+) "
    r"aiter_plugin=(?P<aiter_plugin>\S+) "
    r"enabled=(?P<enabled>\S+) asks_aklr=(?P<asks_aklr>true|false) kill_switch=(?P<kill_switch>\S+) "
    r"config_source=(?P<config_source>\S+) eligible_ops=(?P<eligible_ops>\S*)"
)
# sglang's log prefix of a scheduler: `[2026-12-16 09:22:21 PID109506] `
LOGGER_PID = re.compile(r"PID(\d+)\]")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
# what sglang and AKLR log when the plugin did not load or its hooks did not all apply
FATAL = (
    "Failed to load plugin aklr from group sglang.srt.plugins",
    "Failed to execute general plugin: aklr",
    "Failed to apply hooks to ",
    "aklr: the sglang plugin cannot start",
    "aklr: sglang applied ",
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
MOE_BLOCK_CONTRACTS = re.compile(r"^(qwen2_moe_\w*router\w*|qwen2_moe_mxfp4_moe)@")


def read_processes(text: str) -> dict:
    """A log's processes, by pid: the roles each confirmed with its `aklr applied` lines, and what it logged after."""
    processes: dict[int, dict] = {}
    confirmed_pids: set[int] = set()
    read: dict = {"processes": processes, "malformed": [], "fatal": []}

    def process(pid: int) -> dict:
        blank = {"roles": [], "confirmations": [], "ops": [], "epochs": [], "provider": []}
        return processes.setdefault(pid, blank)

    for line in ANSI.sub("", text).splitlines():
        if any(marker in line for marker in FATAL):
            read["fatal"].append(line.strip()[:300])
        if "aklr applied " in line:
            if applied := APPLIED.search(line):
                pid = int(applied["pid"])
                confirmed_pids.add(pid)
                confirmed = process(pid)
                if applied["role"] not in confirmed["roles"]:
                    confirmed["roles"].append(applied["role"])
                confirmed["confirmations"].append(
                    {
                        "applied": int(applied["applied"]),
                        "registered": int(applied["registered"]),
                        "targets": [t for t in applied["targets"].split(",") if t],
                    }
                )
            else:
                read["malformed"].append(line.strip()[:300])
        if "aklr aiter_provider status" in line:
            if provider := PROVIDER.search(line):
                # logged while the plugin registers, before the process's `aklr applied` line
                process(int(provider["pid"]))["provider"].append(provider.groupdict())
            else:
                read["malformed"].append(line.strip()[:300])
        for pid, *rest in OP.findall(line):
            if int(pid) in confirmed_pids:
                processes[int(pid)]["ops"].append((int(pid), *rest))
        if epoch := EPOCH.search(line):
            logged_by = LOGGER_PID.search(line[: epoch.start()])
            if logged_by and int(logged_by[1]) in confirmed_pids:
                processes[int(logged_by[1])]["epochs"].append(int(epoch[1]))
    return read


def schedulers_of(processes: dict[int, dict]) -> dict[int, dict]:
    return {pid: process for pid, process in sorted(processes.items()) if "scheduler" in process["roles"]}


def r3_guard(text: str) -> dict:
    """The routing-replay guard on a run's log. sglang records each MoE layer's experts inside select_experts and
    the trainer replays them: no process may have hooked select_experts, and no scheduler may have served a whole
    MoE block.

    `pass` needs a log that would show a served block: the schedulers hooked the block routes, and the run is
    traced at route level (AKLR_TRACE=plugin or all) or at op level (op or all: every distinct dispatch is logged
    once, served or not; op alone prints no route line)."""
    text = ANSI.sub("", text)
    processes = read_processes(text)["processes"]
    schedulers = schedulers_of(processes)
    hooked = sorted(
        f"pid {pid} ({'/'.join(process['roles'])})"
        for pid, process in processes.items()
        if any(SELECT_EXPERTS in confirmation["targets"] for confirmation in process["confirmations"])
    )
    routes: dict[str, dict[str, set]] = {}
    for _pid, target, _route, result, reason in PLUGIN.findall(text):
        routes.setdefault(target, {}).setdefault(result, set()).add(reason)
    block = {
        route: {result: sorted(reasons) for result, reasons in sorted(routes.get(route, {}).items())}
        for route in MOE_BLOCK_ROUTES
    }
    op_lines = [line for process in schedulers.values() for line in process["ops"]]
    block_ops = sorted(
        {
            f"{contract} by {kernel}"
            for _pid, contract, _scenario, _point, result, kernel, _reason in op_lines
            if result == "served" and MOE_BLOCK_CONTRACTS.match(contract)
        }
    )
    hooks_block = bool(schedulers) and all(
        any(route in confirmation["targets"] for confirmation in process["confirmations"] for route in MOE_BLOCK_ROUTES)
        for process in schedulers.values()
    )  # fmt: skip
    problems = [f"select_experts is hooked in {who}" for who in hooked]
    if SELECT_EXPERTS in routes:
        problems.append(f"an [aklr plugin] line routes select_experts: {sorted(routes[SELECT_EXPERTS])}")
    problems += [
        f"{route} was served by AKLR with the routing replay on: the block's router is skipped"
        for route in MOE_BLOCK_ROUTES
        if "served" in block[route]
    ]
    problems += [f"a whole MoE block was served with the routing replay on: {served}" for served in block_ops]
    judged_on = "route" if any(block.values()) else "op" if op_lines and hooks_block else None
    if judged_on is None:
        missing = (
            "no [aklr op] line of a scheduler"
            if hooks_block
            else "the schedulers' `aklr applied` lines name no block route"
        )
        problems.append(
            "the log cannot show whether a MoE block was served: no [aklr plugin] line of a block route, and "
            + missing
        )
    return {
        "pass": not problems,
        "judged_on": judged_on,
        "select_experts_hooked_in": hooked,
        "select_experts_routed": SELECT_EXPERTS in routes,
        "moe_block_routes": block,
        "moe_block_routes_hooked": hooks_block,
        "moe_block_ops_served": block_ops,
        "scheduler_op_lines": len(op_lines),
        "problems": problems,
    }


def axes(point: str) -> dict[str, str]:
    return dict(item.split("=", 1) for item in point.split(",") if "=" in item)


def same_point(target: dict, scenario: str, point: str) -> bool:
    """Whether an `[aklr op]` line's scenario and axes are the target's. The two do not name the same axes: a
    schema also states sizes its contract derives from others, and leaves out an axis the contract fills with a
    default. So the axes both name must agree, and the workload's own must all be in the line."""
    wanted, traced = axes(target["point"]), axes(point)
    return (
        scenario == target["scenario"]
        and axes(target["workload_key"]).keys() <= traced.keys()
        and all(traced[axis] == value for axis, value in wanted.items() if axis in traced)
    )


def judge_target(target: dict, lines: list[tuple]) -> dict:
    """How a scheduler's `[aklr op]` lines (pid, contract, scenario, point, result, kernel, reason) answer for one
    target: `served`, or why not. Another kernel at its point, or its contract at another point, is not it."""
    own = [line for line in lines if line[1] == target["contract_id"]]
    at_point = [line for line in own if same_point(target, line[2], line[3])]
    served = {line[5] for line in at_point if line[4] == "served"}
    if served & set(target["kernel_refs"]):
        return {"state": "served"}
    if served:
        return {"state": "other_kernel", "detail": f"its point is served by {sorted(served)}"}
    if at_point:
        reasons = sorted({line[6] for line in at_point})
        return {"state": "fallback", "detail": f"its point falls back: {reasons}"}
    elsewhere = sorted({f"{line[3]} by {line[5]}" for line in own if line[4] == "served"})
    if elsewhere:
        return {"state": "other_point_only", "detail": f"its contract is served only at {elsewhere}"}
    unkeyed = sorted({line[6] for line in own if line[2] == "-"})
    if unkeyed:
        # a call no Point describes: it may have been the target's, and nothing says it was
        return {
            "state": "unkeyed_only",
            "detail": f"its contract only falls back unkeyed ({', '.join(unkeyed)})",
        }
    return {
        "state": "absent",
        "detail": "no line of its point" if own else "no [aklr op] line of its contract",
    }


def leak_errors(log: str) -> list[str]:
    """The lines of AKLR in the log of a run without it."""
    text = ANSI.sub("", log)
    leaks = {
        "aklr applied lines": len(APPLIED.findall(text)),
        "hooked functions": max((int(n) for n, _ in HOOKS.findall(text)), default=0),
        "[aklr plugin] lines": len(PLUGIN.findall(text)),
        "[aklr op] lines": len(OP.findall(text)),
        "providers asking AKLR": sum("aklr" in p["enabled"].split(",") for p in PROVIDER.finditer(text)),
    }
    return [f"AKLR is off and the log has {n} {what}" for what, n in leaks.items() if n]


def hook_errors(label: str, process: dict) -> list[str]:
    """Every process loads the same plugin, so each confirms all it registered, by name."""
    errors = []
    for line in process["confirmations"]:
        hooked = line["targets"]
        missing = [route for route in REQUIRED_ROUTES if route not in hooked]
        if missing or not line["applied"] == line["registered"] == len(hooked) == len(set(hooked)):
            errors.append(
                f"[{label}] applied {line['applied']}/{line['registered']} hooks and names {len(set(hooked))}, "
                f"without {missing}"
            )
    return errors


def provider_errors(label: str, process: dict, aiter_mode: str) -> list[str]:
    lines = process["provider"]
    if aiter_mode == "image":
        return [f"[{label}] [AITER PROVIDER UNEXPECTED] started with AKLR_AITER_PLUGIN={p['aiter_plugin']}, and "
                "the run is on the image's own AITER" for p in lines[:1]]  # fmt: skip
    if process["roles"] != ["scheduler"]:
        return []
    asking = [
        p["role"] == "scheduler"
        and p["aiter_plugin"] == "1"
        and p["asks_aklr"] == "true"
        and "aklr" in p["enabled"].split(",")
        and p["kill_switch"] == "false"
        and p["config_source"] not in ("default-deny", "absent")
        for p in lines
    ]
    if asking and all(asking):
        return []
    return [
        f"[{label}] [AITER PROVIDER UNCONFIRMED] aiter does not ask AKLR in the scheduler as AKLR_AITER_PLUGIN=1 "
        f"means it to: {lines or 'no line'}"
    ]


def epoch_errors(label: str, logged: list[int], expected: int) -> list[str]:
    errors = []
    if not set(range(1, expected + 1)) <= set(logged):
        errors.append(f"[{label}] weight epochs {sorted(set(logged))}, expected 1..{expected}")
    if not is_rising(logged):
        errors.append(f"[{label}] weight epochs are not strictly increasing as logged: {logged}")
    return errors


def is_rising(numbers: list[int]) -> bool:
    return all(b > a for a, b in zip(numbers, numbers[1:]))


def verify(
    log: str,
    *,
    aklr_enabled: bool,
    expected_engines: int,
    aiter_mode: str,
    expect_weight_epochs: int | None = None,
    expect_r3_guard: bool = False,
) -> dict:
    """The startup guard on a run's log: {verdict, errors, weight_epochs, r3_guard}. `expect_weight_epochs`: every
    scheduler logged the epochs 1..N, each once and in rising order. `expect_r3_guard`: r3_guard passes too."""
    if aiter_mode not in ("image", "stack"):
        raise ValueError(f"aiter_mode {aiter_mode!r}: the engines were started on 'image' or 'stack'")
    result: dict = {"gate": "verify_target_served", "aklr_enabled": aklr_enabled}
    if not aklr_enabled:
        errors = leak_errors(log)
        return {**result, "verdict": "FAIL" if errors else "PASS", "errors": errors}

    read = read_processes(log)
    errors = [*read["fatal"], *(f"a line without role and pid: {line}" for line in read["malformed"])]
    for pid, process in sorted(read["processes"].items()):
        label = f"{'/'.join(process['roles']) or 'unconfirmed'} pid={pid}"
        if len(process["roles"]) > 1:
            errors.append(f"[{label}] one process has one role")
        if not process["roles"]:
            errors.append(f"[{label}] logged a provider line and never confirmed its hooks")
        errors += hook_errors(label, process)
        errors += provider_errors(label, process, aiter_mode)
    schedulers = schedulers_of(read["processes"])
    if len(schedulers) != expected_engines:
        kind = "MISSING" if len(schedulers) < expected_engines else "UNEXPECTED"
        errors.append(
            f"[{kind} ENGINES] {len(schedulers)} schedulers confirmed their hooks, {expected_engines} expected"
        )
    if expect_weight_epochs is not None:
        counted = {}
        for pid, process in schedulers.items():
            label, logged = f"scheduler pid={pid}", process["epochs"]
            errors += epoch_errors(label, logged, expect_weight_epochs)
            counted[label] = {
                "logged": len(logged),
                "last": max(logged, default=0),
                "strictly_increasing": is_rising(logged),
            }
        result["weight_epochs"] = {"expected": expect_weight_epochs, "schedulers": counted}
    if expect_r3_guard:
        result["r3_guard"] = r3_guard(log)
        errors += [f"[R3 GUARD] {problem}" for problem in result["r3_guard"]["problems"]]
    return {**result, "verdict": "FAIL" if errors else "PASS", "errors": errors}
