#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The offline rollout sweep of one TP1 SGLang server on one GPU, as paired rounds of fresh servers
(gates/sweep_verdict.py reads the raw file this writes).

    rollout_sweep.py --model-path <ckpt> --work-dir <scratch> --out raw.json --rounds N
        --arm off:off --arm on:on,aklr_src=DIR[,measured_dir=DIR]

  arms     the first is the reference. An on arm serves from its checkout's schemas, or from measured_dir
           (AKLR_MEASURED_DIR). The servers are not traced.
  rounds   a round starts each arm's server once, afresh, on the same GPU, in an order that alternates: A B, B A,
           B A, A B. Two servers of the same code differ and the node drifts; the paired differences of the rounds
           are the sample.
  window   pure decode is wall(n2 new tokens) - wall(n1 new tokens) on a flushed cache; prefill is timed on prompts
           of an exact length, one new token each. A window under --min-window-s is recorded as invalid.
  corpus   every prompt is a list of token ids, the same in every arm and round. The requests are what Miles's
           rollouts send: temperature 1, return_logprob, return_routed_experts.
  value    of the measured passes (after one warm-up pass), the shortest of each wall time: a stall from outside the
           server only ever adds time, and to one pass.

A server that failed and a point that was not validly measured are in the raw file, which is then no measurement. The
defaults are the protocol recipes/sweep_mde_calibration.yaml was measured with: a change of them needs a new calibration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import socket
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BENCHMARKS = Path(__file__).resolve().parents[2]
if str(BENCHMARKS) not in sys.path:  # started by its path, as in a pod: benchmarks/ holds the packages
    sys.path.insert(0, str(BENCHMARKS))
from utils.files import write_json

from rl_e2e.gates.gate_common import Server, aklr_env, holds_aklr, read_evidence
from rl_e2e.gates.sweep_verdict import point_names, protocol_id

AKLR_SITE = Path(__file__).resolve().parent / "aklr_site"  # AKLR's entry points: it is not installed
FILLER = (
    "Let us verify the intermediate algebraic steps carefully. "
    "Consider the recurrence relation a_{n+1} = 3 a_n - 2 a_{n-1} + n^2 with initial conditions a_0 = 1, a_1 = 4. "
    "By characteristic polynomial (r - 1)(r - 2) = 0, the homogeneous solution is c_1 + c_2 2^n. "
)
SUBJECTS = (
    "a triangle inscribed in a circle",
    "the roots of a cubic polynomial",
    "a sequence of partial sums",
    "the number of lattice paths",
    "a system of two congruences",
    "the area under a parabola",
    "an arrangement of coloured beads",
    "the digits of a large power",
    "a random walk on a line",
    "the divisors of a factorial",
    "a tiling of a rectangle",
    "the expected value of a game",
)


def parse_arm(text: str) -> dict:
    name, _, rest = text.partition(":")
    kind, *options = rest.split(",")
    given = dict(option.partition("=")[::2] for option in options)
    arm = {"name": name, "enable": kind == "on", "aklr_src": "", "measured_dir": "", **given}
    is_known = kind in ("off", "on") and given.keys() <= {"aklr_src", "measured_dir"}
    if not name or not is_known or arm["enable"] != bool(arm["aklr_src"]) or (given and not arm["enable"]):
        raise ValueError(f"--arm {text!r}: expected NAME:off or NAME:on,aklr_src=DIR[,measured_dir=DIR]")
    return arm


def round_order(names: list[str], index: int) -> list[str]:
    """The order round `index` starts its two arms in: each is first as often as last over four rounds."""
    return names[::-1] if index % 4 in (1, 2) else names


def prompt_ids(tokenizer, index: int, length: int) -> list[int]:
    """Prompt `index` as exactly `length` token ids: its own opening, then the filler."""
    head = f"Problem {index + 1}. A question about {SUBJECTS[index % len(SUBJECTS)]}, case {index * 7919 + 13}.\n\n"
    if tokenizer is None:  # no model to tokenize for (the tests' server): ids that stand for the same text
        seed = hashlib.sha256(f"{index}:{length}".encode()).digest()
        return [1000 + (seed[i % 32] * 257 + i * 31 + index) % 20000 for i in range(length)]
    ids = list(tokenizer.encode(head, add_special_tokens=False))
    filler = list(tokenizer.encode(FILLER, add_special_tokens=False))
    while len(ids) < length:
        ids.extend(filler)
    return ids[:length]


def build_corpus(tokenizer, protocol: dict) -> tuple[dict, str]:
    corpus = {
        "decode": [
            prompt_ids(tokenizer, i, protocol["ctx_tokens"]) for i in range(max(protocol["decode_bs"]))
        ]
    }
    for point in protocol["prefill"]:
        corpus[point["name"]] = [
            prompt_ids(tokenizer, 1000 + i, point["prompt_tokens"]) for i in range(point["requests"])
        ]
    digest = hashlib.sha256(json.dumps(corpus, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return corpus, digest


def http_post(url: str, payload: dict, timeout: float) -> bytes:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


COUNTS = {
    name: re.compile(rb'"%s"\s*:\s*(\d+)' % name.encode())
    for name in ("prompt_tokens", "completion_tokens", "cached_tokens")
}


def token_counts(body: bytes) -> dict:
    """A reply's token counts, searched for in its tail: with the routing replay a reply carries megabytes of routed
    experts, too much to parse."""
    found = {name: pattern.search(body[-4096:]) or pattern.search(body) for name, pattern in COUNTS.items()}
    return {name: int(match.group(1)) if match else 0 for name, match in found.items()}


class Client:
    def __init__(self, url: str, protocol: dict) -> None:
        self.url, self.protocol = url, protocol
        self.pool = ThreadPoolExecutor(max_workers=128)

    def batch(self, prompts: list[list[int]], new_tokens: int) -> tuple[float, list[str]]:
        """One batch of concurrent requests on a flushed cache: its wall time, and what makes it invalid."""
        payloads = [
            {
                "input_ids": ids,
                "sampling_params": {
                    "max_new_tokens": new_tokens,
                    "temperature": self.protocol["temperature"],
                    "ignore_eos": True,
                },
                "return_logprob": True,
                "return_routed_experts": self.protocol["routing_replay"],
            }
            for ids in prompts
        ]
        http_post(f"{self.url}/flush_cache", {}, 180)
        start = time.perf_counter()
        bodies = list(self.pool.map(lambda p: http_post(f"{self.url}/generate", p, 1800), payloads))
        wall = time.perf_counter() - start  # the replies are read, not parsed, inside the timed window
        counts = [token_counts(body) for body in bodies]
        problems = []
        if any(c["completion_tokens"] != new_tokens for c in counts):
            problems.append("a reply does not have the tokens asked for")
        if any(c["prompt_tokens"] != len(p) for c, p in zip(counts, prompts)):
            problems.append("a reply's prompt_tokens is not the prompt's length")
        if new_tokens == 1 and any(c["cached_tokens"] for c in counts):  # prefill
            problems.append("a prompt was served from the prefix cache")
        return wall, problems

    def window_problems(self, window: float) -> list[str]:
        least = self.protocol["min_window_s"]
        return [f"window {window:.3f} s under {least} s"] if window < least else []

    def decode_point(self, prompts: list[list[int]]) -> dict:
        w1, p1 = self.batch(prompts, self.protocol["n1"])
        w2, p2 = self.batch(prompts, self.protocol["n2"])
        return {
            "batch_size": len(prompts),
            "wall_n1_s": round(w1, 4),
            "wall_n2_s": round(w2, 4),
            "problems": sorted({*p1, *p2, *self.window_problems(w2 - w1)}),
        }

    def prefill_point(self, prompts: list[list[int]]) -> dict:
        wall, problems = self.batch(prompts, 1)
        return {
            "prompt_tokens": sum(len(p) for p in prompts),
            "window_s": round(wall, 4),
            "problems": problems + self.window_problems(wall),
        }

    def one_pass(self, corpus: dict) -> dict:
        points = {
            f"decode_bs{bs}": self.decode_point(corpus["decode"][:bs]) for bs in self.protocol["decode_bs"]
        }
        return points | {p["name"]: self.prefill_point(corpus[p["name"]]) for p in self.protocol["prefill"]}


def launch_values(passes: list[dict], protocol: dict) -> tuple[dict, dict]:
    """(tok/s by point, problems by point) of one server from its measured passes."""
    values, invalid = {}, {}
    for point in point_names(protocol):
        rows = [p[point] for p in passes]
        if problems := sorted({problem for r in rows for problem in r["problems"]}):
            invalid[point] = problems
        elif "batch_size" in rows[0]:
            window = min(r["wall_n2_s"] for r in rows) - min(r["wall_n1_s"] for r in rows)
            values[point] = round(rows[0]["batch_size"] * (protocol["n2"] - protocol["n1"]) / window, 3)
        else:
            values[point] = round(rows[0]["prompt_tokens"] / min(r["window_s"] for r in rows), 3)
    return values, invalid


def arm_env(arm: dict, args: argparse.Namespace, work: Path) -> dict[str, str]:
    """The arm's own variables. PYTHONPATH is built, not inherited: the --site entries, then for an AKLR arm its
    checkout and AKLR's entry points, then what of the caller's PYTHONPATH holds no AKLR."""
    env = aklr_env(arm["enable"], work, trace="", measured_dir=arm["measured_dir"])
    path = list(args.site)
    if arm["enable"]:
        path += [arm["aklr_src"], str(AKLR_SITE)]
    path += [e for e in os.environ.get("PYTHONPATH", "").split(os.pathsep) if e and not holds_aklr(e)]
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(path))
    return env


def port_answers(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(2)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def check_ours(server: Server, model_path: str) -> None:
    """Refuse a server this launch did not start: on a shared node another job's may answer on the port."""
    if server.proc.poll() is not None:
        raise RuntimeError(f"the arm's server exited with {server.proc.returncode}; see {server.log}")
    with urllib.request.urlopen(f"{server.url}/model_info", timeout=30) as response:
        served = json.loads(response.read())["model_path"]
    if Path(served).resolve() != Path(model_path).resolve():
        raise RuntimeError(f"the server on {server.url} serves {served}, not this launch's checkpoint")


def measure(arm: dict, args: argparse.Namespace, corpus: dict, protocol: dict, log: Path) -> dict:
    """One fresh server of an arm: start, warm up, measure, stop."""
    if port_answers(args.port):
        raise RuntimeError(f"port {args.port} answers before the arm's server is started")
    # an arm's servers share their compiled-kernel caches: every start after the first loads what the first built
    work = Path(args.work_dir) / f"arm_{arm['name']}"
    work.mkdir(parents=True, exist_ok=True)
    server = Server(
        args.model_path,
        log,
        arm_env(arm, args, work),
        gpu=args.gpu,
        port=args.port,
        routing_replay=protocol["routing_replay"],
    )
    try:
        startup_s = server.wait_ready()
        check_ours(server, args.model_path)
        client = Client(server.url, protocol)
        passes = [client.one_pass(corpus) for _ in range(protocol["warmup_passes"] + protocol["reps"])]
        check_ours(server, args.model_path)
    finally:
        server.stop()
    evidence = read_evidence(log)
    if evidence["failure_lines"]:
        raise RuntimeError(f"the server's log has {evidence['failure_lines']} failure lines; see {log}")
    if not arm["enable"] and evidence["hooks"] is not None:
        raise RuntimeError("the AKLR-off arm's server logged `aklr hooks`: it is no control arm")
    if arm["enable"] and not evidence["hooks"]:
        raise RuntimeError("the AKLR-on arm's server hooked nothing")
    passes = passes[protocol["warmup_passes"] :]
    values, invalid = launch_values(passes, protocol)
    return {
        "startup_s": round(startup_s, 1),
        "passes": passes,
        "values_tok_s": values,
        "invalid_points": invalid,
    }


def launch(arm: dict, args: argparse.Namespace, corpus: dict, protocol: dict, log: Path) -> dict:
    record, started = {"arm": arm["name"], "log": str(log)}, time.time()
    try:
        record |= {"ok": True, **measure(arm, args, corpus, protocol, log)}
    except Exception as error:  # a server that failed is a result: the verdict reads it from the raw file
        record |= {"ok": False, "error": repr(error)[:2000]}
    return record | {"wall_s": round(time.time() - started, 1)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model-path", required=True, help="the checkpoint, on a node-local disk")
    parser.add_argument("--work-dir", required=True, help="scratch: AKLR's caches")
    parser.add_argument(
        "--out", required=True, type=Path, help="the raw measurements; the server logs go beside it"
    )
    parser.add_argument(
        "--arm", action="append", required=True, help="NAME:off | NAME:on,key=value,... (two)"
    )
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument(
        "--first-round", type=int, default=0, help="where the count starts, for cards that share one sweep"
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--port", type=int, default=31000)
    parser.add_argument("--site", action="append", default=[], help="PYTHONPATH entry of every arm, first")
    protocol = parser.add_argument_group("the protocol (the tests shorten it)")
    protocol.add_argument("--decode-bs", default="32,16,8,4,1")
    protocol.add_argument("--ctx-tokens", type=int, default=3072, help="prompt length of the decode points")
    protocol.add_argument("--n1", type=int, default=128)
    protocol.add_argument("--n2", type=int, default=768)
    protocol.add_argument(
        "--prefill", default="prefill_4k:4096:64,prefill_8k:8192:32", help="NAME:PROMPT_TOKENS:REQUESTS,..."
    )
    # with AKLR on, one request's 640 tokens take 1.8 s
    protocol.add_argument("--min-window-s", type=float, default=1.5)
    protocol.add_argument(
        "--tokenizer", default="model", choices=("model", "none"), help="none: made-up token ids"
    )
    return parser


def protocol_of(args: argparse.Namespace) -> dict:
    return {
        "decode_bs": [int(b) for b in args.decode_bs.split(",")],
        "ctx_tokens": args.ctx_tokens,
        "n1": args.n1,
        "n2": args.n2,
        "prefill": [
            {"name": n, "prompt_tokens": int(t), "requests": int(r)}
            for n, t, r in (item.split(":") for item in args.prefill.split(","))
        ],
        "min_window_s": args.min_window_s,
        "temperature": 1.0,
        "routing_replay": True,
        "warmup_passes": 1,
        "reps": 2,
        "estimator": "min_wall",
    }


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    arms = {arm["name"]: arm for arm in map(parse_arm, args.arm)}
    if len(args.arm) != 2 or len(arms) != 2:
        parser.error("two --arm of two names, the reference first")
    protocol = protocol_of(args)
    tokenizer = None
    if args.tokenizer == "model":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    corpus, corpus_sha = build_corpus(tokenizer, protocol)
    asked = range(args.first_round, args.first_round + args.rounds)
    raw = {
        "protocol": protocol,
        "corpus_sha256": corpus_sha,
        "protocol_id": protocol_id(protocol, corpus_sha),
        "model": Path(args.model_path).name,
        "arms": arms,
        "asked": list(asked),  # a call that is cut short leaves fewer rounds than this
        "rounds": [],
    }

    def terminated(signum, _frame):  # the server under way is stopped on the way out
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminated)
    for index in asked:
        launches = []
        raw["rounds"].append({"round": index, "launches": launches})
        for position, name in enumerate(round_order(list(arms), index)):
            log = args.out.with_suffix("") / f"r{index:02d}_p{position}_{name}.server.log"
            record = launch(arms[name], args, corpus, protocol, log)
            launches.append(record)
            write_json(args.out, raw)
            shown = json.dumps({k: v for k, v in record.items() if k != "passes"})
            print(f"[sweep] round {index} {name}: {shown}", flush=True)


if __name__ == "__main__":
    main()
