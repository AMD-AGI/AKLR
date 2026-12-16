#!/usr/bin/env python3
"""al_eval.py --port P --model NAME [--prompts FILE | --dataset NAME[:CONFIG] --split S --column C] [--n 64]
[--par 16] [--max-tokens 256] [--temperature 0] [--seed 1234] --out FILE: real prompts sent to an OpenAI-compatible
/v1/chat/completions server, the same ones in the same order every run, each request its own fixed seed (--seed plus
its index): the requests accuracy.sh's acceptance-length phases count the server's drafts over, two runs an arm so
the report sees each arm's own spread (one arm's acceptance length has read 20-30% apart between two runs, in
opposite directions: one run an arm decides nothing).

--prompts: a JSONL file (each line a string, or an object with "prompt", "question" or "text") or plain text, a
prompt a line; without it --dataset (default openai/gsm8k:main, its test split's questions, through the datasets
package and its cache). Prints the requests, the tokens generated and the errors; exits 1 when a request failed."""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FIELDS = ("prompt", "question", "text")


def prompts_of_file(path: Path) -> list[str]:
    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            out.append(line)
            continue
        if isinstance(row, str):
            out.append(row)
        elif isinstance(row, dict):
            text = next((row[f] for f in FIELDS if isinstance(row.get(f), str)), None)
            if text is not None:
                out.append(text)
    return out


def prompts_of_dataset(name: str, split: str, column: str) -> list[str]:
    from datasets import load_dataset

    path, _, config = name.partition(":")
    rows = load_dataset(path, config or None, split=split)
    return [str(r[column]) for r in rows]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--model", required=True, help="the served model name")
    p.add_argument("--prompts", type=Path)
    p.add_argument("--dataset", default="openai/gsm8k:main")
    p.add_argument("--split", default="test")
    p.add_argument("--column", default="question")
    p.add_argument("--n", type=int, default=64, help="the first N prompts")
    p.add_argument("--par", type=int, default=16, help="requests at once")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=1234, help="the first request's seed; each next one plus one")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    try:
        prompts = (
            prompts_of_file(a.prompts) if a.prompts else prompts_of_dataset(a.dataset, a.split, a.column)
        )
    except Exception as error:  # noqa: BLE001 (a missing file, the datasets package, the hub)
        print(f"al_eval: no prompts: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    prompts = prompts[: a.n]
    if not prompts:
        print("al_eval: no prompts", file=sys.stderr)
        return 2
    url = f"http://127.0.0.1:{a.port}/v1/chat/completions"

    def one(item):
        i, text = item
        body = {
            "model": a.model,
            "messages": [{"role": "user", "content": text}],
            "max_tokens": a.max_tokens,
            "temperature": a.temperature,
            "seed": a.seed + i,
        }
        req = urllib.request.Request(
            url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                out = json.loads(r.read())
            return (out.get("usage") or {}).get("completion_tokens", 0), ""
        except Exception as error:  # noqa: BLE001 (each failed request is counted and said)
            return 0, f"{type(error).__name__}: {error}"

    t0 = time.time()
    with ThreadPoolExecutor(a.par) as ex:
        results = list(ex.map(one, enumerate(prompts)))
    errors = [e for _, e in results if e]
    doc = {
        "requests": len(prompts),
        "completion_tokens": sum(n for n, _ in results),
        "errors": len(errors),
        "first_error": errors[0] if errors else "",
        "seed": a.seed,
        "temperature": a.temperature,
        "max_tokens": a.max_tokens,
        "source": str(a.prompts) if a.prompts else f"{a.dataset} {a.split} {a.column}",
        "seconds": round(time.time() - t0, 1),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, indent=1))
    print(
        f"al_eval: {doc['requests']} requests, {doc['completion_tokens']} tokens, {doc['errors']} errors "
        f"({doc['source']}, seed {a.seed}+i, temperature {a.temperature}) in {doc['seconds']} s"
    )
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
