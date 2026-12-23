#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""L1b / L2: did the model's own process, in every rollout engine, serve what the change adds?

A rollout engine is three processes that each load AKLR's plugin: the engine, the scheduler, which runs the model,
and the detokenizer. Only the scheduler's lines say what the model ran, so the gate first binds each engine's
scheduler by the line AKLR logs once sglang applied its hooks,

    aklr applied M/N sglang hooks on sglang <version>; role=<role> pid=<pid> targets=<target>,...

and reads nothing of any other process: a line is a process's by the pid in it, and counts only after that pid's
`aklr applied` line. With AKLR on it refuses to run without `scheduler` among the roles it must see (a detokenizer
that hooked all its routes proves nothing of a scheduler that did not), and without the targets to look for. Every
scheduler answers for itself: one that serves a target does not cover another that falls back.

The logs are one per engine (`--log ENGINE=PATH`), or the run's one log of all its Ray actors (`--run-log`), where
an engine is counted by its scheduler: Ray's actor prefix is not on every line there, and Miles's router is an
actor of the engines' class.

Then, per point the change adds or edits (gates/verify_bench_contract.py --out-targets), it looks in the
scheduler's `[aklr op]` lines for the point itself served by the change's kernel:

    [aklr op] pid=<scheduler> contract=<id> scenario=<name> point=<axes> result=served kernel=<lang:name:hash> ...

Anything short of that fails the point: no line of it, a fallback, the same point served by another kernel (the
one the base already had), the contract served only at other points, or only the unkeyed fallback of a call no
Point describes (`scenario=- point=-`), which cannot be told from a call that never was the target's. A line
carries the axes of its contract's domain and a target those its schema file states: the ones both name are
compared, and the workload's own must be in the line. An axis the contract leaves any size (`any_size_axes`) is
not compared: a line carries the call's own size there. Only a point registered beforehand as another model's
(`uncovered`) is not looked for; a point that had to be served is never moved there afterwards. An unkeyed fallback
beside a served target is listed (`unkeyed_fallback_warnings`) and fails nothing.

The targets file is read whole or not at all (gates/targets_contract.py): its fields, its mode and commits
(`--expect-tested`; for a pull request `--expect-base` and `--expect-pr-head` too), its counts, the digest of all
of it and, where it has no point to serve, a reason its counts bear out. `--aiter-mode` says which AKLR_AITER_PLUGIN
the engines were started with and has no default: under `stack` (1) and `capture` every scheduler's own
`aklr aiter_provider status` line must say so and show no kill switch (under `stack`, aiter asking AKLR); under
`image` (unset or 0) a log in which any process logged such a line fails.

A change without a kernel to measure (`has_bench_paths=false`) has no such point: the engines' schedulers must have
applied every required route, and moved the weight epoch as often as `--expect-weight-epochs` says.

With AKLR off the gate checks the opposite: every engine there, and no AKLR line in any of them.

Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

BENCHMARKS = Path(__file__).resolve().parents[2]
if str(BENCHMARKS) not in sys.path:  # started by its path, as in a pod: benchmarks/ holds the packages
    sys.path.insert(0, str(BENCHMARKS))
from rl_e2e.gates import targets_contract
from rl_e2e.gates.gate_common import EPOCH, HOOKS, OP, PLUGIN, write_json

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
# the role that runs the model: with AKLR on, no caller's list of roles leaves it out
MODEL_ROLES = frozenset({"scheduler"})
_UPDATER = "sglang.srt.model_executor.model_runner_components.weight_updater.WeightUpdater"
# the routes audited on sglang-miles for a Qwen3.5 rollout engine (AKLR tests/plugins/sglang/test_miles_compat.py)
REQUIRED_ROUTES = (
    f"{_UPDATER}.end_weight_update",
    f"{_UPDATER}.update_weights_from_disk",
    f"{_UPDATER}.update_weights_from_ipc",
    "sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward",
    "sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet._forward_input_proj",
    "sglang.srt.models.qwen3_5.Qwen3_5AttentionDecoderLayer.self_attention",
    "sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock.forward",
    "sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock._forward_router_experts",
)


def same_point(target: dict, scenario: str, point: str) -> bool:
    """Whether an `[aklr op]` line's scenario and axes are the target's: the axes the line and the target's schema
    both name, the any-size ones aside (gates/targets_contract.py)."""
    return targets_contract.same_point(target, scenario, point)


def same_kernel(target: dict, kernel: str) -> bool:
    """Whether a line's kernel (`language:schema name:hash prefix`) is one of the names the target's kernel may be
    traced under, as the bench contract gate read them from the commit's schemas: the whole name, not its hash."""
    return kernel in target["kernel_refs"]


def read_processes(text: str) -> dict:
    """A log's processes, by pid: the roles each confirmed with its `aklr applied` lines, and what it logged
    after: its `[aklr op]` lines, its weight epochs, aiter's account of its providers. A line is a process's by
    the pid in it, not by where the line stands: Ray's actor prefix is missing behind a progress bar, so a line
    counts only after the pid's `aklr applied` line."""
    processes: dict[int, dict] = {}
    confirmed_pids: set[int] = set()
    read: dict = {"processes": processes, "malformed": [], "fatal": [], "epochs": set()}

    def process(pid: int) -> dict:
        blank = {
            "roles": [],
            "confirmations": [],
            "ops": [],
            "epochs": set(),
            "epoch_order": [],
            "provider": [],
        }
        return processes.setdefault(pid, blank)

    for line in ANSI.sub("", text).splitlines():
        for marker in FATAL:
            if marker in line:
                read["fatal"].append(line.strip()[:300])
        if "aklr applied " in line:
            applied = APPLIED.search(line)
            if applied is None:
                read["malformed"].append(line.strip()[:300])
            else:
                pid = int(applied["pid"])
                confirmed_pids.add(pid)
                confirmed = process(pid)
                if applied["role"] not in confirmed["roles"]:
                    confirmed["roles"].append(applied["role"])
                confirmed["confirmations"].append(
                    {
                        "role": applied["role"],
                        "applied": int(applied["applied"]),
                        "registered": int(applied["registered"]),
                        "sglang": applied["version"],
                        "targets": [t for t in applied["targets"].split(",") if t],
                    }
                )
        if "aklr aiter_provider status" in line:
            provider = PROVIDER.search(line)
            if provider is None:
                read["malformed"].append(line.strip()[:300])
            else:
                # logged while the plugin registers, before the process's `aklr applied` line
                process(int(provider["pid"]))["provider"].append(
                    {
                        "role": provider["role"],
                        "aiter_plugin": provider["aiter_plugin"],
                        "enabled": [] if provider["enabled"] == "none" else provider["enabled"].split(","),
                        "asks_aklr": provider["asks_aklr"] == "true",
                        "kill_switch": provider["kill_switch"],
                        "config_source": provider["config_source"],
                        "eligible_ops": [op for op in provider["eligible_ops"].split(",") if op],
                    }
                )

        def is_bound(pid: str) -> bool:
            return int(pid) in confirmed_pids

        for pid, *rest in OP.findall(line):
            if is_bound(pid):
                processes[int(pid)]["ops"].append((int(pid), *rest))
        epoch = EPOCH.search(line)
        if epoch is not None:
            logged_by = LOGGER_PID.search(line[: epoch.start()])
            if logged_by is None:
                read["epochs"].add(int(epoch[1]))
            elif is_bound(logged_by[1]):
                processes[int(logged_by[1])]["epochs"].add(int(epoch[1]))
                processes[int(logged_by[1])]["epoch_order"].append(int(epoch[1]))
    return read


# The rollout routing replay (R3): sglang records each MoE layer's routed experts inside select_experts and the
# trainer replays them. AKLR on sglang-miles must leave select_experts sglang's own, and must not serve a MoE
# block as one op, router included: either would skip that record (gates/gate_g2_routing_replay.py holds a
# server to the same two things; this is the same guard on the log of a whole training run).
SELECT_EXPERTS = "sglang.srt.layers.moe.topk.select_experts"
MOE_BLOCK_ROUTES = (
    "sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock.forward",
    "sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock._forward_router_experts",
)


# the ops that serve a whole MoE block, router included (AKLR aklr/plugins/sglang/models/qwen2_moe/contract.py): the
# block routes dispatch to them, and a served one is in the op-level trace whatever the route-level trace says
MOE_BLOCK_CONTRACTS = re.compile(r"^(qwen2_moe_\w*router\w*|qwen2_moe_mxfp4_moe)@")


def r3_guard(text: str) -> dict:
    """The routing-replay guard on a run's log: no process hooked select_experts (not in an `aklr applied` line's
    targets, no `[aklr plugin]` line of it), and no scheduler served a whole MoE block: no block route with
    result=served (the route-level trace, AKLR_TRACE=plugin or all) and no served op of a block contract (the
    op-level trace, AKLR_TRACE=op or all).

    `pass` needs the log to be able to show a served block: the schedulers hooked the block routes (their
    `aklr applied` lines name them) and the run is traced, at route level (a line of a block route) or at op
    level (the schedulers logged `[aklr op]` lines: every distinct dispatch is logged once, served or not, so a
    block that was served would be among them). AKLR_TRACE=op prints no route line at all."""
    text = ANSI.sub("", text)
    read = read_processes(text)
    hooked = sorted({f"pid {pid} ({'/'.join(process['roles'])})" for pid, process in read["processes"].items()
                     for confirmation in process["confirmations"] if SELECT_EXPERTS in confirmation["targets"]})  # fmt: skip
    schedulers = {
        pid: process for pid, process in read["processes"].items() if "scheduler" in process["roles"]
    }
    routes: dict[str, dict[str, set]] = {}
    for _pid, target, _route, result, reason in PLUGIN.findall(text):
        routes.setdefault(target, {}).setdefault(result, set()).add(reason)
    block = {route: {result: sorted(reasons) for result, reasons in sorted(routes.get(route, {}).items())}
             for route in MOE_BLOCK_ROUTES}  # fmt: skip
    op_lines = [line for process in schedulers.values() for line in process["ops"]]
    block_ops = sorted(
        {
            f"{line[1]} by {line[5]}"
            for line in op_lines
            if line[4] == "served" and MOE_BLOCK_CONTRACTS.match(line[1])
        }
    )
    hooks_block = bool(schedulers) and all(
        any(route in confirmation["targets"] for confirmation in process["confirmations"] for route in MOE_BLOCK_ROUTES)
        for process in schedulers.values())  # fmt: skip
    problems = [f"select_experts is hooked in {who}" for who in hooked]
    if SELECT_EXPERTS in routes:
        problems.append(f"an [aklr plugin] line routes select_experts: {sorted(routes[SELECT_EXPERTS])}")
    problems += [f"{route} was served by AKLR with the routing replay on: the block's router is skipped"
                 for route in MOE_BLOCK_ROUTES if "served" in block[route]]  # fmt: skip
    problems += [f"a whole MoE block was served with the routing replay on: {served}" for served in block_ops]
    traced = "route" if any(block.values()) else "op" if op_lines and hooks_block else None
    if traced is None:
        problems.append("the log cannot show whether a MoE block was served: no [aklr plugin] line of a block route, and "
                        + ("no [aklr op] line of a scheduler" if hooks_block else "the schedulers' `aklr applied` lines name no block route"))  # fmt: skip
    return {"pass": not problems, "judged_on": traced, "select_experts_hooked_in": hooked,
            "select_experts_routed": SELECT_EXPERTS in routes, "moe_block_routes": block,
            "moe_block_routes_hooked": hooks_block, "moe_block_ops_served": block_ops,
            "scheduler_op_lines": len(op_lines), "problems": problems}  # fmt: skip


def judge_target(target: dict, lines: list[tuple]) -> dict:
    """How a scheduler's `[aklr op]` lines (pid, contract, scenario, point, result, kernel, reason) answer for one
    target: `served`, or why not."""
    own = [line for line in lines if line[1] == target["contract_id"]]
    at_point = [line for line in own if same_point(target, line[2], line[3])]
    served = [line for line in at_point if line[4] == "served"]
    if any(same_kernel(target, line[5]) for line in served):
        return {"state": "served"}
    if served:
        return {
            "state": "other_kernel",
            "detail": f"its point is served by {sorted({line[5] for line in served})}",
        }
    if at_point:
        return {
            "state": "fallback",
            "detail": f"its point falls back: {sorted({line[6] for line in at_point})}",
        }
    elsewhere = sorted({f"{line[3]} by {line[5]}" for line in own if line[4] == "served"})
    if elsewhere:
        return {"state": "other_point_only", "detail": f"its contract is served only at {elsewhere}"}
    if any(line[2] == "-" and line[3] == "-" for line in own):
        reasons = sorted({line[6] for line in own if line[2] == "-"})
        return {
            "state": "unkeyed_only",
            "detail": f"its contract only falls back unkeyed ({', '.join(reasons)})",
        }
    return {
        "state": "absent",
        "detail": "no [aklr op] line of its contract" if not own else "no line of its point",
    }


def verify(
    engines: dict[str, str],
    *,
    aklr_enabled: bool = True,
    expected_engines: list[str] | int,
    pooled: bool = False,
    schedulers_per_engine: int = 1,
    required_roles: tuple[str, ...] = ("scheduler",),
    required_routes: tuple[str, ...] = REQUIRED_ROUTES,
    targets: dict | None = None,
    expect_tested: str | None = None,
    expect_base: str | None = None,
    expect_pr_head: str | None = None,
    aiter_mode: str | None = None,
    expect_weight_epochs: int | None = None,
    expect_r3_guard: bool = False,
    require: str = "all",
) -> dict:
    """The gate's result: `verdict` PASS or FAIL, each log's bound processes, each target's answer per scheduler.

    `engines` is one log per engine, by name; or, `pooled`, one log of the whole run (Miles's, all Ray actors in
    one file), whose engines are then counted by their schedulers."""
    errors: list[str] = []
    result: dict = {"gate": "verify_target_served", "aklr_enabled": aklr_enabled, "errors": errors}
    names = sorted(engines)
    count = expected_engines if isinstance(expected_engines, int) else len(expected_engines)
    if count < 1 or schedulers_per_engine < 1:
        errors.append("[INVALID CONFIG] expected_engines and schedulers_per_engine must be at least 1")
    if pooled:
        if len(names) != 1 or not isinstance(expected_engines, int):
            errors.append(
                "[INVALID CONFIG] a pooled log is one log, with the number of engines expected in it"
            )
    elif isinstance(expected_engines, int):
        if len(names) < expected_engines:
            errors.append(f"[MISSING ENGINES] {len(names)} engines' logs, {expected_engines} expected")
        elif len(names) > expected_engines:
            errors.append(
                f"[UNEXPECTED ENGINES] {len(names)} engines' logs, {expected_engines} expected: {names}"
            )
    else:
        if missing := sorted(set(expected_engines) - set(names)):
            errors.append(f"[MISSING ENGINES] no log of {missing}")
        if extra := sorted(set(names) - set(expected_engines)):
            errors.append(f"[UNEXPECTED ENGINES] logs of engines outside the expected set: {extra}")

    if not aklr_enabled:
        # the baseline arm: nothing of AKLR in any process of any engine
        for name in names:
            text = ANSI.sub("", engines[name])
            read = read_processes(text)
            leaks = {
                "aklr applied lines": len(APPLIED.findall(text)),
                "hooked functions": max((int(n) for n, _ in HOOKS.findall(text)), default=0),
                "[aklr plugin] lines": len(PLUGIN.findall(text)),
                "[aklr op] lines": len(OP.findall(text)),
                "providers asking AKLR": sum(
                    "aklr" in line["enabled"]
                    for process in read["processes"].values()
                    for line in process["provider"]
                ),
            }
            errors += [f"[{name}] AKLR is off and the log has {n} {what}" for what, n in leaks.items() if n]
        # a pooled baseline log has no line to count its engines by
        result["engines_counted"] = not pooled
        result["verdict"] = "FAIL" if errors else "PASS"
        return result

    roles = set(required_roles)
    if not MODEL_ROLES <= roles:
        errors.append(
            f"[INVALID CONFIG] required_roles={sorted(roles)} must include {sorted(MODEL_ROLES)}: "
            "only the scheduler runs the model"
        )
    if require not in ("all", "any"):
        errors.append(f"[INVALID CONFIG] require={require!r}: expected 'all' or 'any'")
    if aiter_mode not in ("image", "stack", "capture"):
        errors.append(
            f"[INVALID CONFIG] aiter_mode={aiter_mode!r}: say which AKLR_AITER_PLUGIN the engines were started with: "
            "'image' (unset or 0: the image's own AITER), 'stack' (1) or 'capture'"
        )
    if targets is None:
        errors.append(
            "[INVALID CONFIG] the targets are required with AKLR on (gates/verify_bench_contract.py --out-targets): "
            "without them nothing is looked for"
        )
    else:
        found = targets_contract.problems(
            targets, expect_tested=expect_tested, expect_base=expect_base, expect_pr_head=expect_pr_head
        )
        errors += [f"[INVALID TARGETS] {problem}" for problem in found]
        if any(error.startswith("[INVALID TARGETS]") for error in errors):
            targets = {}
    targets = targets or {}
    mandatory, uncovered = list(targets.get("mandatory", ())), list(targets.get("uncovered", ()))
    result["has_bench_paths"] = targets.get("has_bench_paths", bool(mandatory))
    result["measurement_artifact"] = targets.get("measurement_artifact")
    if any(error.startswith(("[INVALID CONFIG]", "[INVALID TARGETS]")) for error in errors):
        result["verdict"] = "FAIL"
        return result

    logs: dict[str, dict] = {}
    seen_texts: dict[str, str] = {}
    seen_pids: dict[int, str] = {}
    schedulers: dict[str, dict] = {}
    for name in names:
        read = read_processes(engines[name])
        processes = read["processes"]
        text_digest = hashlib.sha256(engines[name].encode()).hexdigest()
        if text_digest in seen_texts:
            errors.append(f"[DUPLICATE LOGS] [{name}] is the same log as [{seen_texts[text_digest]}]")
        seen_texts.setdefault(text_digest, name)
        for pid in processes:
            if pid in seen_pids:
                errors.append(
                    f"[DUPLICATE LOGS] pid={pid} confirmed in [{seen_pids[pid]}] and in [{name}]: "
                    "one process of one start is in one engine"
                )
            seen_pids.setdefault(pid, name)
        errors += [f"[{name}] {line}" for line in read["fatal"]]
        errors += [f"[{name}] a confirmation line without role and pid: {line}" for line in read["malformed"]]
        confirmed_roles = sorted({role for process in processes.values() for role in process["roles"]})
        for role in sorted(roles | MODEL_ROLES):
            if role not in confirmed_roles:
                others = [r for r in confirmed_roles if r != role]
                beside = f"; {others} confirmed, which does not stand in for it" if others else ""
                errors.append(f"[{name}] no `aklr applied` line of role {role}{beside}")
        own = {}
        for pid, process in sorted(processes.items()):
            if len(process["roles"]) > 1:
                errors.append(f"[{name}] pid={pid} confirmed as {process['roles']}: one process has one role")
            is_scheduler = "scheduler" in process["roles"]
            role = "/".join(process["roles"]) or "unconfirmed"
            label = (
                (f"scheduler pid={pid}" if pooled else f"{name} pid={pid}")
                if is_scheduler
                else f"{name} {role} pid={pid}"
            )
            for line in process["confirmations"]:
                # every process of the start loads the same plugin: each confirms all it registered, by name
                hooked = line["targets"]
                missing = [route for route in required_routes if route not in hooked]
                counted = line["applied"] == line["registered"] == len(hooked) == len(set(hooked))
                if missing or not counted or not hooked:
                    errors.append(
                        f"[{label}] applied {line['applied']}/{line['registered']} hooks and names {len(set(hooked))}"
                        f", without {missing}"
                    )
            for line in process["provider"]:
                if process["roles"] and line["role"] not in process["roles"]:
                    errors.append(
                        f"[{label}] [AITER PROVIDER UNCONFIRMED] its provider line says role={line['role']}, "
                        f"its confirmation {process['roles']}"
                    )
            if not process["roles"] and process["provider"]:
                errors.append(f"[{name}] pid={pid} logged a provider line and never confirmed its hooks")
            if aiter_mode == "image" and process["provider"]:
                errors.append(
                    f"[{label}] [AITER PROVIDER UNEXPECTED] started with AKLR_AITER_PLUGIN="
                    f"{process['provider'][0]['aiter_plugin']}, and the gate was told the image's own AITER: "
                    "run it with --aiter-mode stack or capture, which hold the scheduler to it"
                )
            if not is_scheduler:
                continue
            own[label] = process
            if aiter_mode in ("stack", "capture"):
                asked = "1" if aiter_mode == "stack" else "capture"
                lines = [line for line in process["provider"] if line["role"] == "scheduler"]
                unhealthy = [
                    line
                    for line in lines
                    if line["aiter_plugin"] != asked
                    or line["kill_switch"] != "false"
                    or line["config_source"] in ("default-deny", "absent")
                    or (aiter_mode == "stack" and not (line["asks_aklr"] and "aklr" in line["enabled"]))
                ]
                if not lines or unhealthy:
                    seen = [
                        (
                            p["role"],
                            p["aiter_plugin"],
                            p["enabled"],
                            p["asks_aklr"],
                            p["kill_switch"],
                            p["config_source"],
                        )
                        for p in process["provider"]
                    ]
                    errors.append(
                        f"[{label}] [AITER PROVIDER UNCONFIRMED] aiter does not ask AKLR in the scheduler as "
                        f"AKLR_AITER_PLUGIN={asked} means it to (role, aiter_plugin, enabled, asks_aklr, kill_switch, "
                        f"config_source: {seen or 'no line'})"
                    )
        wanted = count * schedulers_per_engine if pooled else schedulers_per_engine
        if own and len(own) < wanted:
            errors.append(f"[MISSING ENGINES] [{name}] {len(own)} schedulers, {wanted} expected")
        elif len(own) > wanted:
            errors.append(
                f"[UNEXPECTED ENGINES] [{name}] {len(own)} schedulers, {wanted} expected: {sorted(own)}"
            )
        if len(own) == 1:
            # one scheduler in the log: its weight epochs need no logger prefix to be its own
            next(iter(own.values()))["epochs"] |= read["epochs"]
        if expect_weight_epochs is not None:
            counted = result.setdefault("weight_epochs", {"expected": expect_weight_epochs, "schedulers": {}})
            for label, process in own.items():
                order = process["epoch_order"] or sorted(process["epochs"])
                rising = all(b > a for a, b in zip(order, order[1:]))
                counted["schedulers"][label] = {"logged": len(order), "last": max(order, default=0),
                                                "strictly_increasing": rising}  # fmt: skip
                if not set(range(1, expect_weight_epochs + 1)) <= process["epochs"]:
                    errors.append(
                        f"[{label}] weight epochs {sorted(process['epochs'])}, expected 1..{expect_weight_epochs}"
                    )
                if not rising:
                    # an epoch logged twice, or one that went back: an update that was not counted once
                    errors.append(f"[{label}] weight epochs are not strictly increasing as logged: {order}")
        if expect_r3_guard:
            guard = r3_guard(engines[name])
            result.setdefault("r3_guard", {})[name] = guard
            errors += [f"[{name}] [R3 GUARD] {problem}" for problem in guard["problems"]]
        schedulers |= own
        logs[name] = {
            "processes": {str(pid): process["roles"] for pid, process in sorted(processes.items())},
            "schedulers": sorted(own),
        }
    result["engines"] = logs

    judged = []
    for target in mandatory:
        answers = {label: judge_target(target, process["ops"]) for label, process in schedulers.items()}
        served = [label for label, answer in answers.items() if answer["state"] == "served"]
        passed = bool(answers) and (len(served) == len(answers) if require == "all" else bool(served))
        judged.append({**target, "engines": answers, "pass": passed})
        if not passed:
            name = (
                f"{target['contract_id']} {target['scenario']} {target['point']} {target['kernel_refs'][0]}"
            )
            for label, answer in answers.items():
                if answer["state"] != "served":
                    errors.append(
                        f"[{label}] target not served: {name}: {answer['state']}: {answer['detail']}"
                    )
            if not answers:
                errors.append(f"target not served: {name}: no scheduler to look in")
    result["targets"] = judged
    # registered beforehand as another model's: listed with what the engines did, never failing
    result["uncovered"] = [
        {
            **target,
            "engines": {label: judge_target(target, p["ops"])["state"] for label, p in schedulers.items()},
        }
        for target in uncovered
    ]
    result["unkeyed_fallback_warnings"] = [
        {
            "engine": label,
            "contract": contract,
            "reason": reason,
            "is_a_targets_contract": contract in {t["contract_id"] for t in mandatory},
        }
        for label, process in schedulers.items()
        for contract, reason in sorted({(line[1], line[6]) for line in process["ops"] if line[2] == "-"})
    ]
    result["verdict"] = "FAIL" if errors else "PASS"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--log", action="append", default=[], metavar="ENGINE=PATH", help="one engine's log")
    parser.add_argument(
        "--run-log", help="one log of all engines (Miles's run log): engines are counted by scheduler"
    )
    parser.add_argument(
        "--schedulers-per-engine", type=int, default=1, help="more than 1 with --tp-size above 1"
    )
    parser.add_argument("--expected-engines", type=int, required=True)
    parser.add_argument("--aklr", choices=("on", "off"), default="on")
    parser.add_argument("--required-role", action="append", default=[], help="default: scheduler")
    parser.add_argument(
        "--targets", help="gates/verify_bench_contract.py --out-targets; required with --aklr on"
    )
    parser.add_argument(
        "--aiter-mode",
        choices=("image", "stack", "capture"),
        help="required with --aklr on: the AKLR_AITER_PLUGIN the engines were started with: image (unset or 0), "
        "stack (1) or capture. stack and capture hold every scheduler to its `aklr aiter_provider status` line; "
        "image fails a log that contains one",
    )
    parser.add_argument(
        "--expect-tested", help="required with --aklr on: the commit the run's AKLR checkout is at"
    )
    parser.add_argument("--expect-base", help="a pull request's base; required for a pull request's targets")
    parser.add_argument("--expect-pr-head", help="a pull request's head, where it is not the commit tested")
    parser.add_argument(
        "--expect-weight-epochs",
        type=int,
        help="every scheduler logged weight epochs 1..N, each once and in rising order",
    )
    parser.add_argument("--expect-r3-guard", action="store_true",
                        help="the run has the rollout routing replay on: select_experts is not hooked and no MoE "
                        "block route is served")  # fmt: skip
    parser.add_argument(
        "--require", choices=("all", "any"), default="all", help="engines that must serve a target"
    )
    parser.add_argument("--out-json")
    args = parser.parse_args()
    if bool(args.log) == bool(args.run_log):
        parser.error("give each engine's log with --log, or the run's one log with --run-log")
    engines = {}
    paths = set()
    for item in args.log:
        name, _, path = item.partition("=")
        if not name or not path or name in engines or Path(path).resolve() in paths:
            parser.error(f"--log {item}: each engine once, as NAME=PATH, each with a log of its own")
        paths.add(Path(path).resolve())
        engines[name] = Path(path).read_text(errors="replace")
    if args.run_log:
        engines = {"run": Path(args.run_log).read_text(errors="replace")}
    result = verify(
        engines,
        aklr_enabled=args.aklr == "on",
        expected_engines=args.expected_engines,
        pooled=bool(args.run_log),
        schedulers_per_engine=args.schedulers_per_engine,
        required_roles=tuple(args.required_role) or ("scheduler",),
        targets=json.loads(Path(args.targets).read_text()) if args.targets else None,
        aiter_mode=args.aiter_mode,
        expect_tested=args.expect_tested,
        expect_base=args.expect_base,
        expect_pr_head=args.expect_pr_head,
        expect_weight_epochs=args.expect_weight_epochs,
        expect_r3_guard=args.expect_r3_guard,
        require=args.require,
    )
    if args.out_json:
        write_json(args.out_json, result)
    served = sum(target["pass"] for target in result.get("targets", ()))
    print(
        f"verify_target_served: {result['verdict']} (AKLR {args.aklr}, "
        f"{sum(len(log['schedulers']) for log in result.get('engines', {}).values())} schedulers bound, "
        f"{served}/{len(result.get('targets', ()))} targets served, "
        f"{len(result.get('unkeyed_fallback_warnings', ()))} unkeyed fallbacks listed)"
    )
    for error in result["errors"]:
        print(f"  FAIL {error}")
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
