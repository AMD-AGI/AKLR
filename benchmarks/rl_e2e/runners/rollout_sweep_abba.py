#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Ruler A: the offline rollout sweep of one TP1 SGLang server on one GPU, measured as paired rounds of fresh
servers so that two arms can be told apart (gates/sweep_verdict.py reads what this writes).

Why not one server per arm, once (an earlier single-pass sweep, n1=64 n2=128): with no AKLR op served at
all, that sweep showed +7.99% at bs=16 and +2.02% at bs=32 between its two arms (the G3 pair of 2026-12-16). Its timed window
was 0.27-0.69 s, each arm was one server, and the arms ran in one order. Here:

  window   pure decode is wall(n2 new tokens) - wall(n1 new tokens) on a flushed cache, n1=128 and n2=768 by
           default: 640 steps, 2.7 s at bs=1 to 6.9 s at bs=32 on MI355X. A window under --min-window-s is
           recorded as invalid, not used. Prefill is timed on prompts of exactly 4096 and 8192 tokens (one new
           token each), enough of them to fill the window too.
  corpus   fixed: every prompt is a list of token ids of an exact length, the same in every arm and round
           (its sha256 is in the output). Requests are what Miles's rollouts send: temperature 1, return_logprob,
           and return_routed_experts when the engines run the routing replay (the default, as the recipe).
  warm-up  the same for every server: --warmup-passes whole passes over every point, thrown away; then --reps
           measured passes. A server's value at a point takes each wall time as the shortest of the passes
           (--estimator min_wall): a stall from outside the server adds time to one batch of one pass, and
           6 of the 384 batches of the A/A run on a shared node had one of 0.7 to 4.1 s.
  rounds   a round starts every arm's server once, afresh, one after another on the same GPU, in an order that
           alternates: A B, B A, B A, A B, ... (three arms rotate too). A round gives one paired difference a
           comparison; the differences of the rounds are the sample. Two servers of the same code differ
           (process placement, compiled caches), so a comparison within one pair of servers would call that
           difference a result; drift (the node warming, a neighbour's load) is cancelled by the alternation.

An arm is NAME:off or NAME:on[,key=value...]:
  aklr_src=DIR       the AKLR checkout of this arm (base-ON and head-ON are two checkouts)
  measured_dir=DIR   AKLR_MEASURED_DIR (validate's schemas/ of L1a's run); without it AKLR serves from the checkout's
                     own schemas, where a pull request's new kernels have no speedup yet: that is the ablation
                     arm (head-ON without this change's targets), no reinstall needed
  disable=IDS        AKLR_DISABLE (contract ids, '+' separated): the other ablation, a whole contract off
  aiter_mode=image|stack|capture   AKLR_AITER_PLUGIN unset | 1 | capture
  env=K=V+K=V        further variables of this arm's server
Timing arms are quiet (no AKLR_TRACE, no AKLR_EXPORT). --evidence-arm NAME[,NAME] starts those arms once more
after the rounds, traced (AKLR_TRACE=all), and runs one pass: the first one's
server log is what gates/verify_target_served.py reads.

--append continues a file written before with more rounds: the one re-test gates/sweep_verdict.py may ask for.
--resume is for a call that was cut short (a preempted job, made again as it was): the file's whole rounds are
kept and its last segment is finished; the file is written after every server. A file is continued only with the
inputs it was measured with: the protocol and corpus, the arms, what the arms' checkouts and measured directories hold
(arm_identity: the commit, a digest of aklr/ and of the measured directory) and the caller's --fingerprint. A server that
failed, or that measured a point invalidly (a window under the minimum), makes the run exit 1; a file that
records one, in a whole round or in the one that was under way when the call was cut, is not resumed (exit 1);
--rerun-failed-rounds REASON sets such rounds aside in the file (rounds_rerun, with their errors) and measures
them again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BENCHMARKS = Path(__file__).resolve().parents[2]
if str(BENCHMARKS) not in sys.path:  # started by its path, as in a pod: benchmarks/ holds the packages
    sys.path.insert(0, str(BENCHMARKS))
from rl_e2e.gates.gate_common import Server, aklr_env, holds_aklr, read_evidence
from rl_e2e.gates.sweep_verdict import ESTIMATORS, launch_values, protocol_id

RAW_VERSION = 1
FILLER = (
    "Let us verify the intermediate algebraic steps carefully. "
    "Consider the recurrence relation a_{n+1} = 3 a_n - 2 a_{n-1} + n^2 with initial conditions a_0 = 1, a_1 = 4. "
    "By characteristic polynomial (r - 1)(r - 2) = 0, the homogeneous solution is c_1 + c_2 2^n. "
)
SUBJECTS = (
    "a triangle inscribed in a circle", "the roots of a cubic polynomial", "a sequence of partial sums",
    "the number of lattice paths", "a system of two congruences", "the area under a parabola",
    "an arrangement of coloured beads", "the digits of a large power", "a random walk on a line",
    "the divisors of a factorial", "a tiling of a rectangle", "the expected value of a game",
)  # fmt: skip


def parse_arm(text: str) -> dict:
    name, _, rest = text.partition(":")
    kind, *options = rest.split(",")
    if not name or kind not in ("off", "on"):
        raise ValueError(f"--arm {text!r}: expected NAME:off or NAME:on[,key=value...]")
    arm = {"name": name, "enable": kind == "on", "aklr_src": "", "measured_dir": "", "disable": "",
           "aiter_mode": "image", "env": {}}  # fmt: skip
    for option in options:
        key, _, value = option.partition("=")
        if key == "env":
            arm["env"] = dict(item.split("=", 1) for item in value.split("+") if item)
        elif key == "disable":
            arm["disable"] = value.replace("+", ",")
        elif key in ("aklr_src", "measured_dir", "aiter_mode"):
            arm[key] = value
        else:
            raise ValueError(f"--arm {text!r}: unknown option {key!r}")
    if not arm["enable"] and (arm["aklr_src"] or arm["measured_dir"] or arm["disable"]):
        raise ValueError(f"--arm {text!r}: an off arm takes no AKLR options")
    if arm["enable"] and not arm["aklr_src"]:
        raise ValueError(f"--arm {text!r}: an on arm needs aklr_src=<AKLR checkout>")
    return arm


def tree_sha256(root: Path) -> str | None:
    """sha256 over the files of a directory (their relative paths and contents), caches left out."""
    if not root.is_dir():
        return None
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix not in (".pyc", ".pyo"):
            digest.update(str(path.relative_to(root)).encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def arm_identity(arm: dict) -> dict:
    """What an AKLR arm is made of, whatever its paths are called: the checkout's commit where it is a git
    checkout, the contents of its aklr/ tree, and the contents of its measured directory."""
    if not arm["enable"]:
        return {}
    head = None
    if (Path(arm["aklr_src"]) / ".git").exists():
        done = subprocess.run(
            ["git", "-C", arm["aklr_src"], "rev-parse", "HEAD"], capture_output=True, text=True
        )
        head = done.stdout.strip() or None
    return {
        "aklr_head": head,
        "aklr_tree_sha256": tree_sha256(Path(arm["aklr_src"]) / "aklr"),
        "measured_sha256": tree_sha256(Path(arm["measured_dir"])) if arm["measured_dir"] else None,
    }


def sound(record: dict) -> bool:
    """A server's record the verdict can use: it ran to the end and measured every point validly. A window under
    the protocol's minimum is not a number to leave out and judge around: the round is measured again."""
    return bool(record.get("ok")) and not record.get("invalid_points")


def round_order(names: list[str], index: int) -> list[str]:
    """The order a round starts its arms in. Two arms: A B, B A, B A, A B, ... Every arm is first as often as
    last over each run of 2 * len(names) rounds."""
    shift = (index // 2) % len(names)
    order = names[shift:] + names[:shift]
    return order[::-1] if index % 2 else order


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


def http_post(url: str, payload: dict | None, timeout: float) -> bytes:
    data = json.dumps(payload).encode() if payload is not None else b"{}"
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


COUNTS = {name: re.compile(rb'"%s"\s*:\s*(\d+)' % name.encode()) for name in
          ("prompt_tokens", "completion_tokens", "cached_tokens")}  # fmt: skip


def token_counts(body: bytes) -> dict:
    """A reply's token counts, read from its tail without parsing it: with the routing replay a reply carries
    megabytes of routed experts, and parsing those in this process would be timed as the server's."""
    tail = body[-4096:] if len(body) > 8192 else body
    found = {name: pattern.search(tail) or pattern.search(body) for name, pattern in COUNTS.items()}
    return {name: int(match.group(1)) if match else 0 for name, match in found.items()}


class Client:
    def __init__(self, url: str, protocol: dict, workers: int = 128) -> None:
        self.url, self.protocol = url, protocol
        self.pool = ThreadPoolExecutor(max_workers=workers)

    def flush(self) -> None:
        http_post(f"{self.url}/flush_cache", None, 180)

    def batch(self, prompts: list[list[int]], new_tokens: int) -> tuple[float, list[dict]]:
        """One batch of concurrent requests on a flushed cache: its wall time and each reply's token counts."""
        payloads = [
            {
                "input_ids": ids,
                "sampling_params": {
                    "max_new_tokens": new_tokens,
                    "temperature": self.protocol["temperature"],
                    "ignore_eos": True,
                },
                "return_logprob": True,
                **({"return_routed_experts": True} if self.protocol["routing_replay"] else {}),
            }
            for ids in prompts
        ]
        self.flush()
        start = time.perf_counter()
        bodies = list(self.pool.map(lambda p: http_post(f"{self.url}/generate", p, 1800), payloads))
        wall = time.perf_counter() - start  # the replies are read, not parsed, inside the timed window
        return wall, [token_counts(body) for body in bodies]

    def decode_point(self, prompts: list[list[int]]) -> dict:
        n1, n2 = self.protocol["n1"], self.protocol["n2"]
        w1, r1 = self.batch(prompts, n1)
        w2, r2 = self.batch(prompts, n2)
        window, steps, bs = w2 - w1, n2 - n1, len(prompts)
        problems = []
        if window < self.protocol["min_window_s"]:
            problems.append(f"window {window:.3f} s under {self.protocol['min_window_s']} s")
        if any(r["completion_tokens"] != n for rs, n in ((r1, n1), (r2, n2)) for r in rs):
            problems.append("a reply does not have the tokens asked for")
        if any(r["prompt_tokens"] != len(p) for rs in (r1, r2) for r, p in zip(rs, prompts)):
            problems.append("a reply's prompt_tokens is not the prompt's length")
        return {
            "kind": "decode",
            "batch_size": bs,
            "wall_n1_s": round(w1, 4),
            "wall_n2_s": round(w2, 4),
            "window_s": round(window, 4),
            "ms_per_step": round(window / steps * 1000.0, 4) if window > 0 else None,
            "tok_s": round(bs * steps / window, 2) if window > 0 else None,
            "valid": not problems,
            "problems": problems,
        }

    def prefill_point(self, prompts: list[list[int]]) -> dict:
        wall, replies = self.batch(prompts, 1)
        tokens = sum(len(p) for p in prompts)
        problems = []
        if wall < self.protocol["min_window_s"]:
            problems.append(f"window {wall:.3f} s under {self.protocol['min_window_s']} s")
        if any(r["prompt_tokens"] != len(p) for r, p in zip(replies, prompts)):
            problems.append("a reply's prompt_tokens is not the prompt's length")
        if any(r["cached_tokens"] for r in replies):
            problems.append("a prompt was served from the prefix cache")
        return {
            "kind": "prefill",
            "requests": len(prompts),
            "prompt_tokens": tokens,
            "window_s": round(wall, 4),
            "tok_s": round(tokens / wall, 1),
            "valid": not problems,
            "problems": problems,
        }

    def one_pass(self, corpus: dict) -> dict:
        points = {}
        for bs in self.protocol["decode_bs"]:
            points[f"decode_bs{bs}"] = self.decode_point(corpus["decode"][:bs])
        for point in self.protocol["prefill"]:
            points[point["name"]] = self.prefill_point(corpus[point["name"]])
        return points


def arm_env(arm: dict, args, work: Path, *, traced: bool) -> dict[str, str]:
    """The arm's own variables. PYTHONPATH is built here, not inherited: --site entries (both arms: the megatron
    shim, a stack AITER), then for an AKLR arm its checkout and a dist-info with AKLR's entry points, then
    whatever of the caller's PYTHONPATH holds no AKLR."""
    env = aklr_env(
        arm["enable"],
        work,
        disable=arm["disable"],
        export=False,
        trace="all" if traced else "",
        measured_dir=arm["measured_dir"],
        aiter_mode=arm["aiter_mode"],
    )
    path = list(args.site)
    if arm["enable"]:
        site = Path(args.work_dir) / "aklr_site"
        info = site / "aklr-0.1.dev0.dist-info"
        info.mkdir(parents=True, exist_ok=True)
        (info / "METADATA").write_text("Metadata-Version: 2.1\nName: aklr\nVersion: 0.1.dev0\n")
        (info / "entry_points.txt").write_text(
            "[sglang.srt.plugins]\naklr = aklr.plugins.sglang:register\n\n"
            "[aiter.plugins]\naklr = aklr.plugins.aiter.provider:provider\n"
        )
        path += [arm["aklr_src"], str(site)]
    path += [e for e in os.environ.get("PYTHONPATH", "").split(os.pathsep) if e and not holds_aklr(e)]
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(path))
    env.update(arm["env"])
    return env


def answers(port: int) -> bool:
    """Whether something already listens on the port: its numbers would be taken for the arm's."""
    with socket.socket() as probe:
        probe.settimeout(2)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def free_port() -> int:
    """A port nothing listens on now. Leases of one node share its network: a fixed port is another job's too."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def is_ours(server: Server, model_path: str) -> None:
    """The server that answers on the port is the one this launch started: it serves this launch's checkpoint
    (asked where the server can say; a server of another job on the same port, on a shared node, answered an
    arm's readiness check once, and the arm's requests after it)."""
    served = None
    for endpoint in ("model_info", "get_model_info"):  # the second is the name older servers have
        try:
            with urllib.request.urlopen(f"{server.url}/{endpoint}", timeout=30) as response:
                served = json.loads(response.read()).get("model_path")
            break
        except (urllib.error.URLError, OSError, ValueError, AttributeError):
            continue
    if served is not None and Path(served).resolve() != Path(model_path).resolve():
        raise RuntimeError(f"the server on {server.url} serves {served}, not this launch's checkpoint")


def alive(server: Server) -> None:
    if server.proc.poll() is not None:
        raise RuntimeError(f"the arm's server exited with {server.proc.returncode}; see {server.log}")


def wait_ready(server: Server, timeout: float) -> float:
    start = time.time()
    while time.time() - start < timeout:
        alive(server)
        try:
            with urllib.request.urlopen(f"{server.url}/health_generate", timeout=30) as response:
                if response.status == 200:
                    alive(server)  # the answer is this server's only if this server is still up
                    return time.time() - start
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(server.poll_s)
    raise TimeoutError(f"server not ready after {timeout:.0f} s; see {server.log}")


def launch(arm: dict, args, corpus: dict, protocol: dict, tag: str, *, traced: bool = False) -> dict:
    """One fresh server of an arm: start, warm up, measure, stop. Returns the launch's record."""
    # an arm's servers share their compiled-kernel caches: every start after the first loads what the first built
    work = Path(args.work_dir) / f"arm_{arm['name']}"
    work.mkdir(parents=True, exist_ok=True)
    log = Path(args.log_dir) / f"{tag}.server.log"
    started = time.time()
    env = arm_env(arm, args, work, traced=traced)
    record: dict = {
        "arm": arm["name"],
        "tag": tag,
        "log": str(log),
        "traced": traced,
        "started_at": started,
        "ok": False,
    }
    port = args.port or free_port()
    if answers(
        port
    ):  # a server left by a run that was killed, or another job's: every arm would be timed on it
        record.update(error=f"port {port} already answers before the arm's server is started", wall_s=0.0)
        return record
    server = Server(
        args.model_path,
        log,
        env,
        gpu=args.gpu,
        port=port,
        routing_replay=protocol["routing_replay"],
        extra_args=tuple(args.server_arg),
    )
    try:
        record["startup_s"] = round(wait_ready(server, args.ready_timeout), 1)
        is_ours(server, args.model_path)
        client = Client(server.url, protocol)

        def one_pass() -> dict:
            points = client.one_pass(corpus)
            alive(server)  # a pass is this server's only if it outlived it
            return points

        if traced:
            record["passes"] = [one_pass()]
        else:
            for _ in range(protocol["warmup_passes"]):
                one_pass()
            record["passes"] = [one_pass() for _ in range(protocol["reps"])]
            record["values_tok_s"], record["invalid_points"] = launch_values(record, protocol)
        record["ok"] = True
    except Exception as e:  # the launch is recorded as failed; the round, and the verdict, say so
        record["error"] = repr(e)[:2000]
    finally:
        server.stop()
    record["wall_s"] = round(time.time() - started, 1)
    evidence = read_evidence(log)
    record["evidence"] = {
        k: evidence[k]
        for k in (
            "hooks",
            "hook_lines",
            "sglang",
            "routes_served",
            "ops_served",
            "failure_lines",
            "tolerated_warnings",
        )
    }
    if record["ok"] and evidence["failure_lines"]:
        record["ok"], record["error"] = (
            False,
            f"the server's log has {evidence['failure_lines']} failure lines",
        )
    # an AKLR-off arm that logged a hook line is not a control arm
    if not arm["enable"] and evidence["hook_lines"]:
        record["ok"], record["error"] = False, "the AKLR-off arm's server logged `aklr hooks`"
    if arm["enable"] and not evidence["hooks"]:
        record["ok"], record["error"] = (
            False,
            record.get("error") or "the AKLR-on arm's server hooked nothing",
        )
    return record


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model-path", required=True, help="the checkpoint, on a node-local disk")
    parser.add_argument("--work-dir", required=True, help="scratch: AKLR caches and the dist-info site")
    parser.add_argument("--log-dir", default=None, help="server logs (default: <out>'s directory)/sweep_logs")
    parser.add_argument("--out", required=True, help="the raw measurements (json)")
    parser.add_argument("--append", action="store_true", help="continue --out with more rounds (the re-test)")
    parser.add_argument("--resume", action="store_true",
                        help="a call that was cut short (a preempted job) made again: when --out is there, finish its"
                        " last segment from the first round that is not whole; when it is not, start as usual")  # fmt: skip
    parser.add_argument(
        "--arm", action="append", default=[], required=True, help="NAME:off | NAME:on,key=value,..."
    )
    parser.add_argument("--compare", action="append", default=[], help="ROLE:REFERENCE:CANDIDATE, kept for the verdict"
                        " (roles: incremental, ablation, global, aa)")  # fmt: skip
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--first-round", type=int, default=0,
                        help="a new file's first round index. Cards of one pod that each run rounds of the same sweep at"
                        " once (rl_e2e/run_track_b.py) give each card its own indices, so that the order alternates"
                        " from card to card as it would from round to round on one card")  # fmt: skip
    parser.add_argument("--reps", type=int, default=2, help="measured passes per server")
    parser.add_argument("--warmup-passes", type=int, default=1)
    parser.add_argument("--estimator", default="min_wall", choices=ESTIMATORS,
                        help="a server's value at a point from its passes (gates/sweep_verdict.py point_value)")  # fmt: skip
    parser.add_argument("--decode-bs", default="32,16,8,4,1")
    parser.add_argument("--ctx-tokens", type=int, default=3072, help="prompt length of the decode points")
    parser.add_argument("--n1", type=int, default=128)
    parser.add_argument("--n2", type=int, default=768)
    parser.add_argument("--prefill", default="prefill_4k:4096:64,prefill_8k:8192:32",
                        help="NAME:PROMPT_TOKENS:REQUESTS,... ('' for none)")  # fmt: skip
    parser.add_argument("--min-window-s", type=float, default=2.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--no-routing-replay", action="store_true", help="engines without the routing replay (R3)"
    )
    parser.add_argument("--tokenizer", default="model", choices=("model", "none"),
                        help="none: ids that need no tokenizer (the tests' server)")  # fmt: skip
    parser.add_argument(
        "--site", action="append", default=[], help="PYTHONPATH entry of every arm, first (repeatable)"
    )
    parser.add_argument(
        "--server-arg", action="append", default=[], help="a further sglang.launch_server argument"
    )
    parser.add_argument("--evidence-arm", default="", help="start these arms (comma separated) once more, traced:"
                        " the first is the one the served gate reads")  # fmt: skip
    parser.add_argument("--fingerprint", default=None, help="the caller's digest of everything this run depends on;"
                        " a file with another one is not continued (--append, --resume)")  # fmt: skip
    parser.add_argument("--rerun-failed-rounds", default="", metavar="REASON",
                        help="with --resume: rounds with a server that failed, whole or cut short, are set aside"
                        " (rounds_rerun, with this reason) and measured again; without it the file is not resumed")  # fmt: skip
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--port", type=int, default=0, help="0 (the default): a free port for every server")
    parser.add_argument("--ready-timeout", type=float, default=2400.0)
    parser.add_argument("--note", default="")
    args = parser.parse_args()

    out = Path(args.out)
    args.log_dir = args.log_dir or str(out.parent / "sweep_logs")
    arms = {a["name"]: a for a in map(parse_arm, args.arm)}
    if len(arms) != len(args.arm) or len(arms) < 2:
        parser.error("--arm: at least two arms, each named once")
    comparisons = []
    for text in args.compare:
        role, reference, candidate = (text.split(":") + ["", ""])[:3]
        if role not in ("incremental", "ablation", "global", "aa") or {reference, candidate} - set(arms):
            parser.error(
                f"--compare {text!r}: ROLE:REFERENCE:CANDIDATE with roles incremental|ablation|global|aa"
            )
        comparisons.append({"role": role, "reference": reference, "candidate": candidate})
    protocol = {
        "decode_bs": [int(b) for b in args.decode_bs.split(",") if b],
        "ctx_tokens": args.ctx_tokens,
        "n1": args.n1,
        "n2": args.n2,
        "prefill": [
            {"name": n, "prompt_tokens": int(t), "requests": int(r)}
            for n, t, r in (item.split(":") for item in args.prefill.split(",") if item)
        ],
        "min_window_s": args.min_window_s,
        "temperature": args.temperature,
        "routing_replay": not args.no_routing_replay,
        "warmup_passes": args.warmup_passes,
        "reps": args.reps,
        "estimator": args.estimator,
    }
    tokenizer = None
    if args.tokenizer == "model":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    corpus, corpus_sha = build_corpus(tokenizer, protocol)
    pid = protocol_id(protocol, corpus_sha)

    # what the arms are made of, beyond their paths: a path that now holds another commit, or a measured directory written
    # again, is another arm, and rounds measured before must not be continued with it
    identity = {name: arm_identity(arm) for name, arm in arms.items()}
    evidence_arms = [name for name in args.evidence_arm.split(",") if name]
    if set(evidence_arms) - set(arms):
        parser.error(f"--evidence-arm {args.evidence_arm!r}: not arms of the run")
    resumed = args.resume and out.exists()
    if args.append and args.resume:
        parser.error("--append adds a segment, --resume finishes the last one: not both")
    if args.append or resumed:
        raw = json.loads(out.read_text())
        same = {
            "the protocol or the corpus": raw["protocol_id"] == pid,
            "the arms": raw["arms"] == arms and raw.get("arm_order") == list(arms),
            "what the arms' checkouts and measured directories hold": raw.get("arm_identity") == identity,
            "the caller's fingerprint": raw.get("fingerprint") == args.fingerprint,
        }
        if not all(same.values()):
            differs = ", ".join(name for name, ok in same.items() if not ok)
            print(f"[sweep] {out} was measured with other inputs ({differs}): not continued", file=sys.stderr)
            return 64
        raw["comparisons"] = comparisons or raw["comparisons"]
    else:
        raw = {
            "tool": "rollout_sweep_abba",
            "raw_version": RAW_VERSION,
            "protocol": protocol,
            "corpus_sha256": corpus_sha,
            "protocol_id": pid,
            "model": Path(args.model_path).name,
            "tokenizer": args.tokenizer,
            "arms": arms,
            "arm_order": list(arms),
            "arm_identity": identity,
            "fingerprint": args.fingerprint,
            "comparisons": comparisons,
            "rounds": [],
            "rounds_rerun": [],
            "segments": [],
            "note": args.note,
        }
    if resumed:
        # First, before any round is set aside: a server the file already records as failed. It may be in a whole
        # round or in the round that was under way when the call was cut (its first arm failed, its second never
        # ran): either way it happened, and running on would lose it. The call stops here unless the caller says
        # why those rounds are measured again; then they are kept in the file, with their errors, beside the
        # rounds that replace them.
        broken = [r for r in raw["rounds"] if not all(sound(server) for server in r["launches"])]
        if broken and not args.rerun_failed_rounds:
            for r in broken:
                for server in r["launches"]:
                    if not sound(server):
                        print(f"[sweep] round {r['round']} {server['arm']} failed before this call: "
                              f"{server.get('error') or server.get('invalid_points') or 'the server failed'}",
                              file=sys.stderr)  # fmt: skip
            print(f"[sweep] {out} records {len(broken)} round(s) with a server that failed: not resumed. "
                  "--rerun-failed-rounds REASON sets them aside in the file and measures them again.", file=sys.stderr)  # fmt: skip
            return 1
        raw.setdefault("rounds_rerun", []).extend(
            {
                "round": r["round"],
                "reason": args.rerun_failed_rounds,
                "whole": len(r["launches"]) == len(arms),
                "servers": [
                    {k: server.get(k) for k in ("arm", "ok", "error", "invalid_points", "log")}
                    for server in r["launches"]
                ],
            }
            for r in broken
        )
        # the rounds that are whole and sound are kept; the one that was under way is run again
        raw["rounds"] = [r for r in raw["rounds"] if len(r["launches"]) == len(arms) and r not in broken]
        raw.pop("evidence_launch", None)
        raw.pop("evidence_launches", None)
        segment = raw["segments"][-1]
        last = segment["first_round"] + segment["rounds"]
        todo = [i for i in range(last) if i not in {r["round"] for r in raw["rounds"]}]
        segment.setdefault("resumed_at_round", []).append(todo[0] if todo else last)
    else:
        if args.first_round and (args.append or raw["rounds"]):
            parser.error(
                "--first-round numbers the rounds of a new file: not with --append or a file that has rounds"
            )
        first = len(raw["rounds"]) or args.first_round
        last = first + args.rounds
        todo = list(range(first, last))
        if args.rounds > 0:  # a call for the traced start alone adds no rounds, and is no segment
            raw["segments"].append({
                "first_round": first,
                "rounds": args.rounds,
                "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "gpu": args.gpu,
            })  # fmt: skip

    def save() -> None:
        out.parent.mkdir(parents=True, exist_ok=True)
        raw["rounds"].sort(key=lambda r: r["round"])
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(json.dumps(raw, indent=1, sort_keys=True) + "\n")
        tmp.replace(out)

    def terminated(
        signum, _frame
    ):  # a lease that ends: the server of the launch under way is stopped on the way out
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminated)
    names = list(arms)
    # a server that failed in a round already in the file (--append) is a failure of this file still
    failed = sum(not sound(server) for r in raw["rounds"] for server in r["launches"])
    for index in todo:
        order = round_order(names, index)
        this_round = {"round": index, "order": order, "launches": []}
        raw["rounds"].append(this_round)
        for position, name in enumerate(order):
            record = launch(arms[name], args, corpus, protocol, f"r{index:02d}_p{position}_{name}")
            record["position"] = position
            this_round["launches"].append(record)
            failed += not sound(record)
            save()
            print(f"[sweep] round {index} {name}: " + json.dumps(
                {k: record.get(k) for k in ("ok", "startup_s", "wall_s", "values_tok_s", "invalid_points", "error")}
            ), flush=True)  # fmt: skip
    for name in evidence_arms:
        record = launch(arms[name], args, corpus, protocol, f"evidence_{name}", traced=True)
        raw.setdefault("evidence_launches", {})[name] = record
        if name == evidence_arms[0]:
            raw["evidence_launch"] = record  # the first one named: the arm the served gate reads
        failed += not record["ok"]
        save()
        print(f"[sweep] evidence {name}: ok={record['ok']} log={record['log']}", flush=True)
    if todo:
        raw["segments"][-1]["ended"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
