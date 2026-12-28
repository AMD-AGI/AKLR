# SPDX-License-Identifier: MIT
"""Run InferenceX's bench_serving for one concurrency, with the arguments of its fixed-seq client_argv."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from utils.server import execution_env, run_client

# A dry run's seed is this far past its point's, wrapped into the client's uint32 seeds, so its prompts are none of
# any point's a prefix cache would serve.
DRY_RUN_SEED_OFFSET = 1_000_000


def num_prompts(workload: dict, conc: int) -> int:
    return max(workload["num_prompts_per_conc"] * conc, workload["min_num_prompts"])


def dry_run_prompts(workload: dict, conc: int) -> int:
    return workload["dry_run_prompts_per_conc"] * conc


def client_argv(
    base_url: str,
    served_model_name: str,
    tokenizer: str,
    workload: dict,
    conc: int,
    result: Path,
    dry_run: bool = False,
) -> list[str]:
    """--backend vllm requests OpenAI /v1/completions, which SGLang and vLLM both serve.

    A dry run sends dry_run_prompts_per_conc × conc prompts of its own seed and no warm-ups. The client's warm-ups
    are a wave or two that start and finish together; only waves that drift apart make the server meet, and compile,
    the mixes of prefills and decodes the point will measure."""
    seed = workload["seed"] + conc
    if dry_run:
        seed = (seed + DRY_RUN_SEED_OFFSET) % 2**32
    prompts = dry_run_prompts(workload, conc) if dry_run else num_prompts(workload, conc)
    warmups = 0 if dry_run else workload["warmups_per_conc"] * conc
    return [
        sys.executable, "-m", "infx.bench_serving.benchmark_serving",
        "--backend", "vllm",
        "--base-url", base_url,
        "--model", served_model_name,
        "--tokenizer", tokenizer,
        "--trust-remote-code",
        "--dataset-name", "random",
        "--random-input-len", str(workload["isl"]),
        "--random-output-len", str(workload["osl"]),
        "--random-range-ratio", str(workload["random_range_ratio"]),
        "--seed", str(seed),
        "--num-prompts", str(prompts),
        "--max-concurrency", str(conc),
        "--request-rate", "inf",
        "--ignore-eos",
        "--num-warmups", str(warmups),
        "--percentile-metrics", "ttft,tpot,itl,e2el",
        "--save-result",
        "--result-dir", str(result.parent),
        "--result-filename", result.name,
    ]  # fmt: skip


def environment(inferencex: Path) -> dict[str, str]:
    return {**execution_env(), "PYTHONPATH": str(inferencex)}


def run(argv: list[str], inferencex: Path, log: Path, timeout: float) -> int:
    with log.open("w") as output:
        return run_client(
            argv,
            cwd=inferencex,
            env=environment(inferencex),
            stdout=output,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
