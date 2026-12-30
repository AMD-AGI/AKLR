# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""NIAH: lm-eval's RULER needle-in-a-haystack tasks through /v1/completions, one lm-eval run per length.

lm-eval's own RULER tasks generate 500 samples at every length; aklr_ruler.py generates the configured
number with the same generator, template and seed, so the tasks here are aklr_<RULER task>.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from accuracy.suites import effective_samples, latest_results, score

MODULE = Path(__file__).resolve().parent / "ruler" / "aklr_ruler.py"
SGLANG_KV = re.compile(r"\bmax_total_num_tokens=(\d+)\b")
VLLM_KV = re.compile(r"GPU KV cache size:\s*([\d,]+)\s*tokens")

TASK_YAML = """task: aklr_{task}
dataset_path: ""
dataset_name: ""
output_type: generate_until
test_split: test
custom_dataset: !function aklr_ruler.{task}
doc_to_text: "{{{{input}}}}"
doc_to_target: "{{{{outputs}}}}"
gen_prefix: "{{{{gen_prefix}}}}"
target_delimiter: " "
process_results: !function aklr_ruler.process_results
metric_list:
  - metric: "{length}"
    aggregation: !function aklr_ruler.aggregate_metrics
    higher_is_better: true
generation_kwargs:
  do_sample: false
  temperature: 0.0
  max_gen_toks: {max_gen_toks}
  until: []
repeats: 1
metadata:
  version: 1.0
"""


def kv_tokens(log: str, framework: str) -> int | None:
    """The server's KV cache capacity in tokens, from its startup log; vLLM's engine cores add up."""
    if framework == "sglang":
        found = SGLANG_KV.findall(log)
        return int(found[-1]) if found else None
    found = VLLM_KV.findall(log)
    return sum(int(value.replace(",", "")) for value in found) if found else None


def concurrency(kv: int | None, length: int, suite: dict) -> int:
    """clamp(floor(kv_fraction × KV tokens / (length + max_gen_toks)), 1, max_conc); 1 when KV is unknown."""
    if not kv:
        return 1
    fits = int(suite["kv_fraction"] * kv // (length + suite["max_gen_toks"]))
    return max(1, min(suite["max_conc"], fits))


def write_tasks(directory: Path, suite: dict, length: int) -> Path:
    """One lm-eval task per configured RULER task at this length, beside the dataset module they call."""
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(MODULE, directory / MODULE.name)
    for task in suite["tasks"]:
        (directory / f"aklr_{task}.yaml").write_text(
            TASK_YAML.format(task=task, length=length, max_gen_toks=suite["max_gen_toks"])
        )
    return directory


def argv(
    python: str,
    base_url: str,
    model: str,
    tokenizer: str,
    conc: int,
    context: int,
    tasks: Path,
    length: int,
    out: Path,
    suite: dict,
) -> list[str]:
    model_args = [
        f"model={model}",
        f"base_url={base_url}/v1/completions",
        f"tokenizer={tokenizer}",
        "tokenizer_backend=huggingface",
        "tokenized_requests=False",
        "trust_remote_code=True",
        "max_retries=5",
        f"num_concurrent={conc}",
        "timeout=3600",
        f"max_length={context}",
    ]
    metadata = json.dumps(
        {
            "max_seq_lengths": [length],
            "num_samples": suite["samples"],
            "haystack_repo": suite["dataset"]["repo"],
            "haystack_revision": suite["dataset"]["revision"],
        },
        separators=(",", ":"),
    )
    return [
        python, "-m", "lm_eval", "--model", "local-completions",
        "--include_path", str(tasks),
        "--tasks", *(f"aklr_{task}" for task in suite["tasks"]),
        "--metadata", metadata,
        "--output_path", str(out), "--log_samples",
        "--model_args", ",".join(model_args),
    ]  # fmt: skip


def parse(out: Path, suite: dict, length: int) -> dict:
    """Each task's hit rate and their mean, in points."""
    results = latest_results(out)
    tasks = {}
    for task in suite["tasks"]:
        name = f"aklr_{task}"
        samples = effective_samples(results, name)
        if samples != suite["samples"]:
            raise ValueError(f"{name}: lm-eval scored {samples} of {suite['samples']} samples")
        tasks[task] = score(((results.get("results") or {}).get(name) or {}).get(f"{length},none"), name)
    return {
        "score": round(sum(tasks.values()) / len(tasks), 4),
        "tasks": tasks,
        "samples": suite["samples"] * len(tasks),
    }
