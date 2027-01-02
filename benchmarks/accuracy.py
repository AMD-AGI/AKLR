# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Checks that a model still answers as well with AKLR, by running lm-eval with AKLR off and on.

    python3 benchmarks/accuracy.py --config <yaml> --out <directory>

Run it in the framework's image with AKLR installed, and with lm_eval on PATH. It writes result.json and the
logs to the directory, and fails if a score is lower with AKLR by more than it varies from run to run.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download
from server import HOST, check_machine, first_gpus_of_servers, serve
from task import Config, logger, run_client, run_task

_REQUEST_TIMEOUT_S = 7200
_MAX_ANSWER_TOKENS = 2048  # a model that thinks first needs more than lm-eval's 128 and 256
_MIN_SCORE = 50  # a lower score without AKLR means that the test is set up wrong
_NIAH_TOKENS = 32768


@dataclass(frozen=True)
class _Suite:
    """lm-eval tasks whose scores, in percent, are averaged into one."""

    tasks: tuple[str, ...]
    metric: str
    tolerance: float  # how much lower the score may be with AKLR: it varies from run to run
    arguments: tuple[str, ...] = ()


_SUITES = {
    # flexible-extract takes the last number as the answer, strict-match only one written "#### 18"
    "GSM8K": _Suite(tasks=("gsm8k",), metric="exact_match,flexible-extract", tolerance=1),
    # Needle in a haystack. Some kernels are only used with a long context.
    "NIAH 32K": _Suite(
        tasks=("niah_single_2", "niah_multikey_2", "niah_multivalue"),
        metric=f"{_NIAH_TOKENS},none",
        tolerance=2,
        arguments=("--limit", "100", "--metadata", json.dumps({"max_seq_lengths": [_NIAH_TOKENS]})),
    ),
}


def measure(config: Config, out: Path) -> dict[str, Any]:
    """Scores the model with AKLR off and on, at the same time if the GPUs are enough for two servers."""
    check_machine(config)
    [server] = config.servers
    [concurrency] = server.concurrency
    first_gpus = first_gpus_of_servers(config, server)[:2]

    def score(mode: str, first_gpu: int) -> dict[str, dict[str, float]]:
        scores = {}
        log = out / f"server_{mode}.log"
        with serve(config, server, first_gpu=first_gpu, aklr=mode == "on", log=log) as port:
            for name, suite in _SUITES.items():
                directory = out / f"{name.lower().replace(' ', '_')}_{mode}"
                scores[name] = {"Score (%)": _evaluate(suite, config.weights, port, concurrency, directory)}
                logger.info("AKLR %s, %s: %s", mode, name, scores[name])
        return scores

    with ThreadPoolExecutor(len(first_gpus)) as pool:
        off, on = pool.map(score, ("off", "on"), (first_gpus[0], first_gpus[-1]))
    table, errors = {}, {}
    for name, suite in _SUITES.items():
        score_off, score_on = off[name]["Score (%)"], on[name]["Score (%)"]
        if score_off < _MIN_SCORE:
            errors[name] = f"{name} is too low even without AKLR: {score_off:.1f}"
        elif score_on < score_off - suite.tolerance:
            errors[name] = f"{name} is lower with AKLR: {score_off:.1f} → {score_on:.1f}"
        table[name] = f"{score_on:.1f} {'✗' if name in errors else '✓'}"
    return {"error": "; ".join(errors.values()) or None, "table": table, "details": {"off": off, "on": on}}


def _evaluate(suite: _Suite, weights: str, port: int, concurrency: int, out: Path) -> float:
    model_args = {
        "model": weights,
        "base_url": f"http://{HOST}:{port}/v1/chat/completions",
        "tokenizer": snapshot_download(weights, local_files_only=True),
        "trust_remote_code": True,  # some tokenizers are code in the model's repository
        "tokenized_requests": False,
        "num_concurrent": concurrency,
        "timeout": _REQUEST_TIMEOUT_S,
    }
    command = ["lm_eval", "--model", "local-chat-completions", "--apply_chat_template"]
    command += ["--tasks", ",".join(suite.tasks), *suite.arguments]
    command += ["--model_args", ",".join(f"{name}={value}" for name, value in model_args.items())]
    # until replaces the tasks' stop words: "Question:" would cut off a model that writes it while it thinks
    command += ["--gen_kwargs", f"max_gen_toks={_MAX_ANSWER_TOKENS},until=</s>", "--output_path", str(out)]
    run_client(command, out.with_suffix(".log"))
    [file] = out.rglob("results_*.json")
    results = json.loads(file.read_text())["results"]
    return 100 * sum(results[task][suite.metric] for task in suite.tasks) / len(suite.tasks)


if __name__ == "__main__":
    sys.exit(run_task("Accuracy", __doc__, measure))
