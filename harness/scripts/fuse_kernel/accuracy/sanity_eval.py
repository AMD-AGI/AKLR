#!/usr/bin/env python3
"""sanity_eval.py --port P --model NAME [--out FILE]: a served model's answers to a few prompts whose continuation
any working model knows, against an OpenAI-compatible /v1/completions server: greedy, 16 new tokens, each answer
right when it holds its expected word. Each prompt goes once alone (a decode step of one row, the smallest graph a
server replays) and then all of them twice at once (a few rows a step). A route that serves wrong rows only at some
step sizes (one taken inside a piecewise graph capture, say) turns these answers to noise while the acceptance
length, which only compares the draft with the target, stays as it was: a served check is not passed without them.
The same questions go through /v1/chat/completions (the chat template, as served users send them, each alone and
then all of them twice at once; a reasoning model's answer is read from its reasoning and its content together), and
those answers decide: a chat model's raw
continuation of a bare prompt is noise with every op off (MiniMax-M3.1-Flash on vLLM 0.35, AKLR off: 5 of 12 raw
completions right, the four chat answers right), so the raw completions are said. With --raw (a base model's check)
it is the other way: a base model has no chat template, its chat requests fail, so the raw completions decide and
the chat answers are said. Prints each answer and `sanity: PASS n/n` or `sanity: FAIL k/n` (the gated answers); exits
1 on a wrong gated answer or a failed gated request."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# (prompt, words one of which a right continuation holds), compared lower-cased
PROBES = (
    ("The capital of France is", ("paris",)),
    ("The largest planet in our solar system is", ("jupiter",)),
    ("Water is made of hydrogen and", ("oxygen",)),
    ("Monday, Tuesday, Wednesday,", ("thursday",)),
)
MAX_TOKENS = 16
# the same questions asked through the chat template, and the tokens a reasoning model may spend before its answer
CHAT = (
    ("What is the capital of France? Answer with one word.", ("paris",)),
    ("Which planet is the largest in our solar system? Answer with one word.", ("jupiter",)),
    ("Water is made of hydrogen and which other element? Answer with one word.", ("oxygen",)),
    ("Which day of the week comes after Wednesday? Answer with one word.", ("thursday",)),
)
CHAT_MAX_TOKENS = 512


def right(text: str, words: tuple[str, ...]) -> bool:
    """Whether a completion holds one of its expected words."""
    low = text.lower()
    return any(w in low for w in words)


def complete(url: str, model: str, prompt: str, timeout: float = 120.0) -> tuple[str, str]:
    """(the completion's text, an error or "")."""
    body = {"model": model, "prompt": prompt, "max_tokens": MAX_TOKENS, "temperature": 0}
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = json.loads(r.read())
        return out["choices"][0]["text"], ""
    except Exception as error:  # noqa: BLE001  (a failed request fails the check, whatever failed)
        return "", f"{type(error).__name__}: {error}"


def chat(url: str, model: str, question: str, timeout: float = 300.0) -> tuple[str, str]:
    """(the answer's reasoning and content together, an error or "")."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": question}],
        "max_tokens": CHAT_MAX_TOKENS,
        "temperature": 0,
    }
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            msg = json.loads(r.read())["choices"][0]["message"]
        # vLLM's ChatMessage carries the reasoning as `reasoning` (`reasoning_content` is the request side's deprecated
        # name, and an older server's response field): read either, or a reasoning model's answer sat unread in it
        return (msg.get("reasoning") or msg.get("reasoning_content") or "") + (msg.get("content") or ""), ""
    except Exception as error:  # noqa: BLE001  (a failed request fails the check, whatever failed)
        return "", f"{type(error).__name__}: {error}"


def run_chat(url: str, model: str) -> list[dict]:
    """Each question alone through the chat template (a decode step of one row), then every question twice at once
    (several rows a step): a route that is wrong only at some step sizes shows in the second, and the chat answers are
    what decides."""
    rows = [dict(phase="chat", prompt=q, words=w) for q, w in CHAT]
    for row in rows:
        row["text"], row["error"] = chat(url, model, row["prompt"])
    together = [dict(phase="chat-together", prompt=q, words=w) for q, w in CHAT * 2]
    with ThreadPoolExecutor(len(together)) as pool:
        for row, (text, error) in zip(together, pool.map(lambda r: chat(url, model, r["prompt"]), together)):
            row["text"], row["error"] = text, error
    for row in rows + together:
        row["right"] = not row["error"] and right(row["text"], row["words"])
    return rows + together


def run(url: str, model: str) -> list[dict]:
    """Each probe alone, then every probe twice at once; a row a request."""
    rows = [dict(phase="alone", prompt=p, words=w) for p, w in PROBES]
    for row in rows:
        row["text"], row["error"] = complete(url, model, row["prompt"])
    together = [dict(phase="together", prompt=p, words=w) for p, w in PROBES * 2]
    with ThreadPoolExecutor(len(together)) as pool:
        for row, (text, error) in zip(
            together, pool.map(lambda r: complete(url, model, r["prompt"]), together)
        ):
            row["text"], row["error"] = text, error
    for row in rows + together:
        row["right"] = not row["error"] and right(row["text"], row["words"])
    return rows + together


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", required=True, help="the served model name")
    ap.add_argument("--out", type=Path)
    ap.add_argument(
        "--raw",
        action="store_true",
        help="a base model's check: the raw completions decide, the chat answers are said (no chat template)",
    )
    a = ap.parse_args(argv)
    base = f"http://127.0.0.1:{a.port}/v1"
    raw = run(f"{base}/completions", a.model)
    chats = run_chat(f"{base}/chat/completions", a.model)
    for row in raw:
        row["gated"] = a.raw
    for row in chats:
        row["gated"] = not a.raw
    rows = raw + chats
    for row in rows:
        mark = ("ok " if row["right"] else "BAD") if row["gated"] else ("ok?" if row["right"] else "raw")
        print(f"{mark} {row['phase']:8s} {row['prompt']!r} -> {(row['error'] or row['text'])[-200:]!r}")
    gated = [r for r in rows if r["gated"]]
    good = sum(r["right"] for r in gated)
    verdict = "PASS" if good == len(gated) else "FAIL"
    said_rows, said_what = (chats, "chat answers") if a.raw else (raw, "raw completions")
    said = f" ({said_what} {sum(r['right'] for r in said_rows)}/{len(said_rows)}, said, not gated)"
    print(f"sanity: {verdict} {good}/{len(gated)}{said}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        doc = {"verdict": verdict, "right": good, "total": len(gated), "rows": rows}
        a.out.write_text(json.dumps(doc, indent=1))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
