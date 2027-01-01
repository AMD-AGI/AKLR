# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Measures how much faster AKLR makes a model for a coding agent, by replaying recorded conversations.

    python3 benchmarks/perf_e2e_agentx.py --config <yaml> --out <directory>

Run it in the framework's image with AKLR installed, and with InferenceX's client, agentx, on PATH. It writes
result.json and the logs to the directory.
"""

import json
import shlex
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
from typing import Any

from huggingface_hub import snapshot_download
from server import HOST, check_machine, first_gpus_of_servers, serve
from task import (
    E2E_INTERACTIVITY,
    E2E_LATENCY,
    INTERACTIVITY,
    INTERACTIVITY_P50,
    THROUGHPUT,
    TTFT,
    BenchmarkError,
    Config,
    ServerConfig,
    compare_speed,
    logger,
    run_client,
    run_task,
)


def measure(config: Config, out: Path) -> dict[str, Any]:
    """Measures every concurrency with AKLR off and on, on all GPUs at once.

    Each measurement starts its own server: a used one still has the conversations in its cache.
    """
    check_machine(config)
    largest = max(config.servers, key=lambda server: server.gpus)
    free_gpus: Queue[int] = Queue()
    for first_gpu in first_gpus_of_servers(config, largest):
        free_gpus.put(first_gpu)

    def run(server: ServerConfig, concurrency: int, mode: str) -> dict[str, float]:
        name = f"{mode}_c{concurrency}"
        first_gpu = free_gpus.get()
        try:
            log = out / f"server_{name}.log"
            with serve(config, server, first_gpu=first_gpu, aklr=mode == "on", log=log) as port:
                result = _replay(config.weights, server, concurrency, port, out / f"client_{name}")
        finally:
            free_gpus.put(first_gpu)
        logger.info("AKLR %s, c%d: %s", mode, concurrency, result)
        return result

    with ThreadPoolExecutor(free_gpus.qsize()) as pool:
        runs = {
            (mode, f"c{concurrency}"): pool.submit(run, server, concurrency, mode)
            for server in config.servers
            for concurrency in server.concurrency
            for mode in ("off", "on")
        }
    details: dict[str, dict[str, dict[str, float]]] = {"off": {}, "on": {}}
    for (mode, name), finished in runs.items():
        details[mode][name] = finished.result()
    # not the throughput: it includes the agent's pauses between two requests
    return compare_speed(details, INTERACTIVITY)


def _replay(weights: str, server: ServerConfig, concurrency: int, port: int, out: Path) -> dict[str, float]:
    command = ["agentx", "profile", "--url", f"http://{HOST}:{port}", "--model", weights]
    command += ["--tokenizer", snapshot_download(weights, local_files_only=True)]
    command += ["--tokenizer-trust-remote-code", "--concurrency", str(concurrency)]
    command += ["--output-artifact-dir", str(out), *shlex.split(server.client_args)]
    log = out.with_suffix(".log")
    run_client(command, log)
    result = json.loads((out / "profile_export_aiperf.json").read_text())
    if failed := result["request_error_rate"]["avg"]:
        raise BenchmarkError(f"{failed:.1f}% of the requests failed, see {log.name}")
    return _metrics(result, server.gpus)


def _metrics(result: dict[str, Any], gpus: int) -> dict[str, float]:
    return {
        THROUGHPUT: result["total_token_throughput"]["avg"] / gpus,
        INTERACTIVITY: 1000 / result["inter_token_latency"]["p90"],
        INTERACTIVITY_P50: 1000 / result["inter_token_latency"]["p50"],
        E2E_INTERACTIVITY: result["e2e_normalized_interactivity_p90"]["avg"],
        E2E_LATENCY: result["request_latency"]["p90"] / 1000,
        TTFT: result["time_to_first_token"]["p90"] / 1000,
    }


if __name__ == "__main__":
    sys.exit(run_task("Perf-E2E-AgentX", __doc__, measure))
