# SPDX-License-Identifier: MIT
"""Resolve a workload id to the benchmark that defines it, and to the launch of its server."""

from __future__ import annotations

from pathlib import Path

from e2e_perf.model_config import PLUGIN_SWITCHES, TP_FLAGS, group_key, groups, load_config
from e2e_perf.plan import serving_plan
from e2e_perf.runtime import switches
from utils.files import read_json

GRANT_SECTIONS = {"arguments", "env"}
# What an override may never name: the model, its size and its address, and what selects the version.
FIXED_ARGUMENTS = {flag.lstrip("-") for flag in TP_FLAGS} | {
    "model-path",
    "served-model-name",
    "host",
    "port",
}
FIXED_ENV = {"AKLR_MEASURED_DIR", "AKLR_TRACE", "PYTHONPATH"}


class Refused(Exception):
    """The request asks for something this interface does not run."""


def _workload_id(group: dict, workload: dict) -> str:
    key = group_key(group["model"]["id"], group["target"]["id"], group["framework"]["id"])
    return f"{key}/{workload['id']}"


def workload_ids(config: dict) -> list[str]:
    """Every workload of e2e.yaml, as <model>/<target>/<framework>/<workload>."""
    return [_workload_id(group, workload) for group in groups(config) for workload in group["workloads"]]


def resolve(workload_id: str, concurrency: list[int] | None = None) -> dict:
    """The e2e_perf plan of one workload, at the chosen concurrencies or at all it defines."""
    config = load_config()
    for group in groups(config):
        for workload in group["workloads"]:
            if _workload_id(group, workload) != workload_id:
                continue
            defined = workload["concurrency"]
            if unknown := [conc for conc in concurrency or [] if conc not in defined]:
                raise Refused(
                    f"{workload_id} defines concurrency {', '.join(map(str, defined))}, not {unknown}"
                )
            chosen = [conc for conc in defined if concurrency is None or conc in concurrency]
            return serving_plan({**group, "workloads": [{**workload, "concurrency": chosen}]}, config)
    raise Refused(f"unknown workload {workload_id!r}; the workloads are {', '.join(workload_ids(config))}")


def load_grant(path: Path | None) -> dict:
    """What the workload's owner allows to change: {"arguments"|"env": {name: [permitted values]}}.

    An argument is named without its dashes; one that takes no value is "on" or "off"."""
    if path is None:
        return {}
    grant = read_json(path)
    if not isinstance(grant, dict) or (unknown := set(grant) - GRANT_SECTIONS):
        raise Refused(f"{path}: a grant holds {sorted(GRANT_SECTIONS)}, not {sorted(unknown)}")
    fixed_env = FIXED_ENV.union(*(switches(framework, "enabled") for framework in PLUGIN_SWITCHES))
    for section, fixed in (("arguments", FIXED_ARGUMENTS), ("env", fixed_env)):
        for name, values in grant.get(section, {}).items():
            if name in fixed:
                raise Refused(f"{path}: {name} is fixed by the workload and cannot be granted")
            if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
                raise Refused(f"{path}: {name} needs a list of the permitted values, as strings")
    return grant


def _set_argument(command: list[str], name: str, value: str) -> list[str]:
    flag = f"--{name}"
    new = {"on": [flag], "off": []}.get(value, [flag, value])
    if flag not in command:
        return command + new
    start = command.index(flag)
    takes_value = start + 1 < len(command) and not command[start + 1].startswith("-")
    return command[:start] + new + command[start + 1 + takes_value :]


def resolve_launch(plan: dict, overrides: dict[str, str], grant: dict, version_env: dict[str, str]) -> dict:
    """The server's command and environment: the recipe's, with AKLR on, the overrides and the version's env."""
    launch = plan["recipe"]["launch"]
    command, env = list(launch["command"]), dict(launch["env"])
    for name, value in overrides.items():
        section = next((section for section in grant if name in grant[section]), None)
        if section is None:
            raise Refused(f"{name}={value} is not granted by the workload's owner")
        if value not in grant[section][name]:
            raise Refused(f"{name}={value} is not granted; the permitted values are {grant[section][name]}")
        if section == "env":
            env[name] = value
        else:
            command = _set_argument(command, name, value)
    return {
        "command": command,
        "env": {**env, **switches(plan["framework"]["id"], "enabled"), **version_env},
    }
