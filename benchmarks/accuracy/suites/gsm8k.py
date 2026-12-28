# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""GSM8K: InferenceX's lm-eval task (infx/evals/gsm8k.yaml) through /v1/chat/completions, as InferenceX runs it,
on the configured dataset revision.

5-shot, greedy, the full 1,319-question test split; strict-match and flexible-extract scored.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from accuracy.suites import effective_samples, latest_results, score

TASK = "gsm8k"
TASK_FILE = "infx/evals/gsm8k.yaml"
PATCH = "infx/evals/patches/lm_eval_sitecustomize.py"
# InferenceX's budget: leave room for the prompt, and at most 16K output tokens.
PROMPT_RESERVE = 4096
MAX_OUTPUT_TOKENS = 16384


def max_output_tokens(context: int) -> int:
    budget = context - PROMPT_RESERVE if context > PROMPT_RESERVE else context // 2
    return min(budget, MAX_OUTPUT_TOKENS)


def write_task(inferencex: Path, directory: Path, suite: dict) -> Path:
    """InferenceX's task on this suite's dataset at its pinned revision; InferenceX's names only a repository."""
    task = yaml.safe_load((inferencex / TASK_FILE).read_text())
    task["dataset_path"] = suite["dataset"]["repo"]
    task["dataset_kwargs"] = {**(task.get("dataset_kwargs") or {}), "revision": suite["dataset"]["revision"]}
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / Path(TASK_FILE).name
    path.write_text(yaml.safe_dump(task, sort_keys=False, allow_unicode=True))
    return path


def argv(
    python: str, base_url: str, model: str, task: Path, conc: int, context: int, out: Path, suite: dict
) -> list[str]:
    """lm-eval's command line, InferenceX's lm_eval.run with this suite's few-shot count."""
    model_args = [
        f"model={model}",
        f"base_url={base_url}/v1/chat/completions",
        "api_key=EMPTY",
        "eos_string=</s>",
        "max_retries=5",
        f"num_concurrent={conc}",
        "timeout=1800",
        "tokenized_requests=False",
        f"max_length={context}",
    ]
    return [
        python, "-m", "lm_eval", "--model", "local-chat-completions",
        "--apply_chat_template", "--tasks", str(task),
        "--num_fewshot", str(suite["num_fewshot"]),
        "--output_path", str(out), "--log_samples",
        "--model_args", ",".join(model_args),
        "--gen_kwargs", f"max_tokens={max_output_tokens(context)},temperature=0",
    ]  # fmt: skip


def parse(out: Path, suite: dict) -> dict:
    """The judged score and the other filter's, in points, from lm-eval's results."""
    results = latest_results(out)
    metrics = (results.get("results") or {}).get(TASK) or {}
    samples = effective_samples(results, TASK)
    if samples != suite["samples"]:
        raise ValueError(f"lm-eval scored {samples} of {suite['samples']} questions")
    scores = {
        name: score(metrics.get(f"exact_match,{name}"), name) for name in ("strict-match", "flexible-extract")
    }
    other = "flexible-extract" if suite["metric"] == "strict-match" else "strict-match"
    return {"score": scores[suite["metric"]], "other": {other: scores[other]}, "samples": samples}
