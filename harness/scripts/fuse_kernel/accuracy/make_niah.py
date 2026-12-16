#!/usr/bin/env python3
"""make_niah.py --tokenizer <the model's checkpoint> [--essays <paul_graham_essays parquet>] --out <jsonl>: an 8K-token long-context
retrieval set in the style of RULER's needle-in-a-haystack tasks (Hsieh et al., 2024), scored by exact string match.
Three tasks, 150 prompts each, seed 0:
  mk_essay  Paul Graham essays as the haystack, 4 needles "One of the special magic numbers for <key> is: <7 digits>."
            at random depths, one key asked (RULER niah_multikey_1)
  mv_essay  the same haystack, one key with 4 values, all 4 asked (RULER niah_multivalue)
  mk_uuid   a haystack of nothing but UUID-to-UUID needles, one key asked (RULER niah_multikey_3)
Every prompt starts its haystack at its own random place, so prompts share no prefix past the first sentence (the
servers' prefix caches cannot skip the prefill this set exists to exercise). Each line: task, prompt, answers.
Without --essays the haystack is the Hugging Face dataset ESSAYS, from the hub cache (HF_HUB_CACHE) or fetched into it:
a set is the model's own, its prompts sized by the model's tokenizer, so a model new to the daily e2e gets one by
running this once (accuracy.sh does where NIAH names no file)."""

import argparse
import json
import random
import re
import uuid

HEAD = (
    "Some special magic {kind} are hidden within the following text. Make sure to memorize it. "
    "I will quiz you about the {kind} afterwards.\n"
)
TAIL_ONE = "\nWhat are all the special magic {kind} for {key} mentioned in the provided text? "
TAIL = TAIL_ONE + "The special magic {kind} for {key} mentioned in the provided text are"
NEEDLE = "One of the special magic {kind} for {key} is: {value}."


def load_essays(path):
    try:
        import pyarrow.parquet as pq

        texts = pq.read_table(path).column("text").to_pylist()
    except ImportError:
        import pandas as pd

        texts = pd.read_parquet(path)["text"].tolist()
    text = "\n\n".join(t.strip() for t in texts if t)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 20]


ESSAYS = "baber/paul_graham_essays"  # its essays.parquet: one essay a row, a "text" column


def essays_parquet(given: str) -> str:
    """The essays' parquet: `given` where it names one, else ESSAYS' from the hub cache or fetched into it."""
    if given:
        return given
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(ESSAYS, "essays.parquet", repo_type="dataset", local_files_only=True)
    except Exception:  # noqa: BLE001 -- not in the cache: fetch it
        return hf_hub_download(ESSAYS, "essays.parquet", repo_type="dataset")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", required=True)
    p.add_argument(
        "--essays", default="", help=f"the essays' parquet (default: {ESSAYS}'s, cached or fetched)"
    )
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=150, help="prompts per task")
    p.add_argument("--tokens", type=int, default=8000, help="target prompt length in tokens")
    a = p.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    count = lambda s: len(tok.encode(s, add_special_tokens=False))  # noqa: E731
    rng = random.Random(0)
    sents = load_essays(essays_parquet(a.essays))
    lens = [count(s) + 1 for s in sents]
    words = sorted({w.lower() for s in sents for w in re.findall(r"\b[a-zA-Z]{5,10}\b", s)})
    rows = []

    def essay_prompt(task, kind, needles, key, answers):
        frame = HEAD.format(kind=kind) + TAIL.format(kind=kind, key=key)
        budget = a.tokens - count(frame) - sum(count(n) + 1 for n in needles)
        start, body, used = rng.randrange(len(sents)), [], 0
        i = start
        while used + lens[i % len(sents)] <= budget:
            body.append(sents[i % len(sents)])
            used += lens[i % len(sents)]
            i += 1
        for n in needles:  # at random depths, between sentences
            body.insert(rng.randrange(len(body) + 1), n)
        prompt = HEAD.format(kind=kind) + " ".join(body) + TAIL.format(kind=kind, key=key)
        rows.append({"task": task, "prompt": prompt, "answers": answers})

    for _ in range(a.n):  # mk_essay
        keys = rng.sample(words, 8)
        keys = [f"{keys[2 * j]}-{keys[2 * j + 1]}" for j in range(4)]
        vals = [str(rng.randrange(10**6, 10**7)) for _ in keys]
        needles = [NEEDLE.format(kind="numbers", key=k, value=v) for k, v in zip(keys, vals)]
        q = rng.randrange(4)
        essay_prompt("mk_essay", "numbers", needles, keys[q], [vals[q]])
    for _ in range(a.n):  # mv_essay
        w = rng.sample(words, 2)
        key = f"{w[0]}-{w[1]}"
        vals = rng.sample(range(10**6, 10**7), 4)
        needles = [NEEDLE.format(kind="numbers", key=key, value=v) for v in vals]
        essay_prompt("mv_essay", "numbers", needles, key, [str(v) for v in vals])
    one = count(NEEDLE.format(kind="uuids", key=uuid.UUID(int=0), value=uuid.UUID(int=0))) + 1
    for _ in range(a.n):  # mk_uuid
        frame_key = str(uuid.UUID(int=rng.getrandbits(128), version=4))
        frame = HEAD.format(kind="uuids") + TAIL.format(kind="uuids", key=frame_key)
        k = max(2, (a.tokens - count(frame)) // one)
        pairs = [
            (
                str(uuid.UUID(int=rng.getrandbits(128), version=4)),
                str(uuid.UUID(int=rng.getrandbits(128), version=4)),
            )
            for _ in range(k)
        ]
        key, val = pairs[rng.randrange(k)]
        body = " ".join(NEEDLE.format(kind="uuids", key=x, value=y) for x, y in pairs)
        prompt = HEAD.format(kind="uuids") + body + TAIL.format(kind="uuids", key=key)
        rows.append({"task": "mk_uuid", "prompt": prompt, "answers": [val]})
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    sizes = sorted(count(r["prompt"]) for r in rows)
    print(
        f"wrote {len(rows)} prompts to {a.out}: tokens min {sizes[0]} median {sizes[len(sizes) // 2]} max {sizes[-1]}"
    )


if __name__ == "__main__":
    main()
