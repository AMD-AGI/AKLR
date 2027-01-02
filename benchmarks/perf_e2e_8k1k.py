# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Measures how much faster AKLR makes a model with 8K input and 1K output tokens.

    python3 benchmarks/perf_e2e_8k1k.py --config <yaml> --out <directory>

Run it in the framework's image with AKLR installed. It writes result.json and the logs to the directory.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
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

_INPUT_TOKENS, _OUTPUT_TOKENS = 8192, 1024
_PROMPTS_PER_CONCURRENCY = 10
_MIN_PROMPTS = 100  # with fewer, low concurrencies are too noisy


@dataclass(frozen=True)
class _Client:
    """A framework's own benchmark client."""

    module: str
    arguments: str
    output_option: str  # takes the file of the results
    throughput: str  # the names of two results, which differ
    p90_latency: str


_CLIENTS = {
    "sglang": _Client(
        module="sglang.benchmark.serving",
        # its own warm-up would send the first measured prompt, which would then hit the prefix cache
        arguments="--backend sglang --dataset-name random-ids --tokenize-prompt --random-range-ratio 1.0"
        " --warmup-requests 0",
        output_option="--output-file",
        throughput="total_throughput",
        p90_latency="p90_e2e_latency_ms",
    ),
    "vllm": _Client(
        module="vllm.entrypoints.cli.main",
        arguments="bench serve --dataset-name random --random-range-ratio 0 --ignore-eos --save-result"
        " --percentile-metrics ttft,tpot,e2el --metric-percentiles 90 --trust-remote-code",
        output_option="--result-filename",
        throughput="total_token_throughput",
        p90_latency="p90_e2el_ms",
    ),
}


def measure(config: Config, out: Path) -> dict[str, Any]:
    """Measures every concurrency with AKLR off and on, on all GPUs at once."""
    check_machine(config)
    details: dict[str, dict[str, Any]] = {"off": {}, "on": {}}
    for server in config.servers:
        first_gpus = first_gpus_of_servers(config, server)
        names = [f"c{concurrency}" for concurrency in server.concurrency]
        with ThreadPoolExecutor() as pool:
            shares = [
                pool.submit(
                    _measure_share, config, server, server.concurrency[i :: len(first_gpus)], first_gpu, out
                )
                for i, first_gpu in enumerate(first_gpus[: len(names)])
            ]
        for mode, results in details.items():
            measured = {name: result for share in shares for name, result in share.result()[mode].items()}
            results |= {name: measured[name] for name in names}
    return compare_speed(details)


def _measure_share(
    config: Config, server: ServerConfig, concurrencies: list[int], first_gpu: int, out: Path
) -> dict[str, dict[str, Any]]:
    """Measures some of the concurrencies one after another, AKLR off and then on, on the same GPUs."""
    measured: dict[str, dict[str, Any]] = {"off": {}, "on": {}}
    for mode, results in measured.items():
        log = out / f"server_{mode}_c{concurrencies[0]}.log"
        with serve(config, server, first_gpu=first_gpu, aklr=mode == "on", log=log) as port:
            for concurrency in concurrencies:
                client_log = out / f"client_{mode}_c{concurrency}.log"
                result = _measure_concurrency(config, server.gpus, port, concurrency, client_log)
                results[f"c{concurrency}"] = result
                logger.info("AKLR %s, c%d: %s", mode, concurrency, result)
    return measured


def _measure_concurrency(
    config: Config, gpus: int, port: int, concurrency: int, log: Path
) -> dict[str, float]:
    prompts = _PROMPTS_PER_CONCURRENCY * concurrency
    # The warm-up compiles the kernels. One wave of requests is not enough: later waves drift apart and mix
    # prefill with decode, which calls other kernels. The prompts must not be the measured ones, which would
    # then hit the prefix cache.
    _send(config, port, concurrency, prompts, seed=1_000_000 + concurrency, log=log)
    result = _send(config, port, concurrency, max(_MIN_PROMPTS, prompts), seed=concurrency, log=log)
    client = _CLIENTS[config.framework]
    return {
        THROUGHPUT: result[client.throughput] / gpus,
        INTERACTIVITY: 1000 / result["p90_tpot_ms"],
        INTERACTIVITY_P50: 1000 / result["median_tpot_ms"],
        # every request has the same number of output tokens
        E2E_INTERACTIVITY: _OUTPUT_TOKENS * 1000 / result[client.p90_latency],
        E2E_LATENCY: result[client.p90_latency] / 1000,
        TTFT: result["p90_ttft_ms"] / 1000,
    }


def _send(config: Config, port: int, concurrency: int, prompts: int, seed: int, log: Path) -> dict[str, Any]:
    client, results = _CLIENTS[config.framework], log.with_suffix(".jsonl")
    command = [sys.executable, "-m", client.module, *client.arguments.split()]
    command += [client.output_option, str(results), "--host", HOST, "--port", str(port)]
    command += ["--tokenizer", snapshot_download(config.weights, local_files_only=True)]
    command += ["--random-input-len", str(_INPUT_TOKENS), "--random-output-len", str(_OUTPUT_TOKENS)]
    command += ["--num-prompts", str(prompts), "--max-concurrency", str(concurrency), "--seed", str(seed)]
    command += ["--disable-tqdm"]
    run_client(command, log)
    result = json.loads(results.read_text().splitlines()[-1])  # SGLang's client appends a line
    if result["completed"] != prompts:
        raise BenchmarkError(f"only {result['completed']} of {prompts} requests completed, see {log.name}")
    return result


if __name__ == "__main__":
    sys.exit(run_task("Perf-E2E-8K1K", __doc__, measure))
