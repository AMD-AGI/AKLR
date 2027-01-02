# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Shared by the programs that measure a model: the configuration, the command line and result.json."""

import argparse
import json
import logging
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch
import yaml

logger = logging.getLogger("benchmark")
_CLIENT_TIMEOUT_S = 7200

# What a speed test measures at each concurrency, with the names and formulas of InferenceX's AgentX charts.
# P90 is the slow side: 90% of the requests are at least as fast.
THROUGHPUT = "Token throughput per chip (tok/s)"  # input and output tokens
INTERACTIVITY = "P90 interactivity (tok/s/user)"  # 1 / the time of an output token after the first
INTERACTIVITY_P50 = "P50 interactivity (tok/s/user)"
E2E_INTERACTIVITY = "P90 E2E normalized interactivity (tok/s/user)"  # 1 / the latency per output token
E2E_LATENCY = "P90 E2E latency (s)"
TTFT = "P90 TTFT (s)"


class BenchmarkError(RuntimeError):
    """The measurement failed. The message is shown on the dashboard."""


@dataclass(frozen=True)
class ServerConfig:
    """A command that starts a server, and the concurrencies to measure on it."""

    concurrency: list[int]
    gpus: int  # how many the command uses
    server_args: str
    env: dict[str, str] = field(default_factory=dict)
    aklr_env: dict[str, str] = field(default_factory=dict)  # added to env when AKLR is on
    aklr_args: str = ""  # added to server_args when AKLR is on
    client_args: str = ""  # for the program that sends the requests


@dataclass(frozen=True)
class Config:
    """A file configs/<model>/<framework>/<machine>/<precision>.<task>.yaml, and the GPUs to run it on."""

    machine: str
    framework: str
    model: str  # its name on the dashboard
    precision: str
    weights: str  # on Hugging Face
    source: str
    changes: list[str]
    servers: list[ServerConfig]
    gpu_ids: list[int]


def _load_config(path: Path, gpu_ids: list[int]) -> Config:
    fields = yaml.safe_load(path.read_text())
    fields["servers"] = [ServerConfig(**server) for server in fields["servers"]]
    return Config(machine=path.parts[-2], framework=path.parts[-3], gpu_ids=gpu_ids, **fields)


def run_task(section: str, description: str, measure: Callable[[Config, Path], dict[str, Any]]) -> int:
    """Measures the configuration given on the command line and writes result.json. Returns the exit code.

    section is the task's name on the dashboard. measure returns the result's table and details, and if needed
    its curve and error.
    """
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    suffix = f".{section.lower()}.yaml"
    parser.add_argument("--config", type=Path, required=True, help=f"a *{suffix} file of configs/")
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--gpu-ids", help="consecutive GPUs to run on, such as 0,1,2,3 (default: all)")
    args = parser.parse_args()
    if not args.config.name.endswith(suffix):
        parser.error(f"{section} needs a *{suffix} file, not {args.config.name}")
    path = args.config.resolve()
    if path.parts[-5:-4] != ("configs",):  # the directories tell the framework and the machine
        parser.error(f"{path} is not in configs/<model>/<framework>/<machine>/")
    if args.gpu_ids:
        gpu_ids = [int(gpu) for gpu in args.gpu_ids.split(",")]
    else:
        gpu_ids = list(range(torch.cuda.device_count()))
    if not gpu_ids:
        parser.error("this machine has no GPU that torch can use")
    if gpu_ids != list(range(gpu_ids[0], gpu_ids[-1] + 1)):
        parser.error(f"--gpu-ids must be consecutive, not {args.gpu_ids}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = _load_config(path, gpu_ids)
    args.out.mkdir(parents=True)
    result: dict[str, Any] = {
        "section": section,
        "model": config.model,
        "precision": config.precision,
        "framework": config.framework,
        "machine": config.machine,
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "versions": {name: version(name) for name in ("aklr", config.framework, "amd-aiter", "flydsl")},
        "error": None,
        "table": {},
        "details": {},
    }
    try:
        result |= measure(config, args.out)
    except BenchmarkError as error:
        result["error"] = str(error)
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    logger.info("failed: %s" if result["error"] else "done: %s", result["error"] or result["table"])
    return 1 if result["error"] else 0


def compare_speed(details: dict[str, dict[str, dict[str, float]]]) -> dict[str, Any]:
    """A speed test's part of the result. At each concurrency there are two speedups, on the curve's axes."""
    return {
        "table": {
            name: [f"{on[axis] / details['off'][name][axis]:.2f}x" for axis in (THROUGHPUT, INTERACTIVITY)]
            for name, on in details["on"].items()
        },
        "details": details,
        "curve": {
            "y": THROUGHPUT,
            "x": [INTERACTIVITY, INTERACTIVITY_P50, E2E_INTERACTIVITY, E2E_LATENCY, TTFT],
        },
    }


def run_client(command: list[str], log: Path) -> None:
    """Runs the program that sends the requests. Its output is appended to the log."""
    # The cache with the weights may be read-only and offline. Datasets are downloaded to the default cache.
    env = {
        name: value for name, value in os.environ.items() if name not in ("HF_HUB_CACHE", "HF_HUB_OFFLINE")
    }
    with log.open("a") as output:
        try:
            subprocess.run(
                command,
                env=env,
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=_CLIENT_TIMEOUT_S,
                check=True,
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise BenchmarkError(f"the client failed with {type(error).__name__}, see {log.name}") from error
