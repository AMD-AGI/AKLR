#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Gate G1 (weight reload round trip): AKLR under online weight updates, as Miles's fully async rollouts do them.

For each arm (AKLR off, AKLR off a second time, AKLR on) one TP1 SGLang server is started, and this process, the
trainer's stand-in on its own GPU, pushes the whole checkpoint to it four times over the path Miles uses
(pause_generation in place, begin_weight_update, bucketed update_weights_from_distributed, end_weight_update,
continue_generation): the checkpoint itself while one greedy request is in flight, every float tensor scaled by
1 +/- 5%, by 1 +/- 10%, and the checkpoint again. After each the server scores the same prompts, teacher-forced.

SGLang's BF16 forward of this model is not repeatable token for token, so no fixed tolerance would hold: the prompts
are scored twice at start-up (an arm's own noise), and the second AKLR-off arm gives what two servers of the same
code differ by. The gate passes when, on the AKLR arm:

    1. no call failed, the log has no traceback, AKLR hooked functions and logged one weight epoch per update, each
       with the same number (not 0) of parameters that keep a weight_loader;
    2. the scores follow the weights: they move after the two scaled updates (mean |d logprob| above MIN_SHIFT and
       twice the noise), and are back at the start-up scores after the others (within 1.25 noise + MAX_DIFF);
    3. after every update the scores are as close to the AKLR-off arm's as the second AKLR-off arm's are (within
       1.25 times theirs + MAX_DIFF), without a bias (within MAX_DIFF + three standard errors);
    4. the in-flight request finishes, and the log-probabilities it reported after the pause are those of the same
       tokens scored afresh, as closely as before the pause: a cleared KV or GDN state would show there.

Needs two GPUs of one node (NCCL/RCCL takes one rank a device) and the Miles image's sglang and torch.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time
import zlib
from pathlib import Path

BENCHMARKS = Path(__file__).resolve().parents[2]
if str(BENCHMARKS) not in sys.path:  # started by its path, as in a pod: benchmarks/ holds the packages
    sys.path.insert(0, str(BENCHMARKS))
from utils.files import write_json

from rl_e2e.gates.gate_common import Server, aklr_env, load_prompts, read_evidence

ARMS = ("off", "off2", "on")
AMPLITUDES = (0.05, 0.10)
MAX_DIFF = 0.008  # nats a token
MIN_SHIFT = 0.05
NUM_PROMPTS = 16
INFLIGHT_TOKENS = 384
PAUSE_AFTER_TOKENS = 64
GROUP = "g1_weight_reload"
BUCKET_BYTES = 2 << 30


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--data", required=True, help="jsonl with a 'prompt' field (dapo-math-17k)")
    parser.add_argument("--work-dir", required=True, help="server logs and AKLR's caches")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--server-gpu", required=True)
    parser.add_argument("--sender-gpu", required=True)
    parser.add_argument(
        "--aiter-mode", required=True, choices=("image", "stack"), help="the AKLR arm's AITER"
    )
    parser.add_argument(
        "--server-arg", action="append", default=[], metavar="ARG", help="of every arm's sglang.launch_server"
    )
    return parser.parse_args()


def load_checkpoint(model_path: str):
    """Every tensor of the HF checkpoint but the vision tower's on the sender's GPU, by the names sglang's
    load_weights takes."""
    from safetensors.torch import load_file

    tensors = {}
    for shard in sorted(Path(model_path).glob("*.safetensors")):
        tensors.update(load_file(str(shard), device="cuda"))
    named = [(name, t) for name, t in sorted(tensors.items()) if "visual" not in name]
    if not named:
        raise ValueError(f"no tensors under {model_path}")
    return named


def buckets(named):
    bucket, size = [], 0
    for name, tensor in named:
        nbytes = tensor.numel() * tensor.element_size()
        if bucket and size + nbytes > BUCKET_BYTES:
            yield bucket
            bucket, size = [], 0
        bucket.append((name, tensor))
        size += nbytes
    if bucket:
        yield bucket


def perturbed(name: str, tensor, amplitude: float):
    """The tensor of an update: a float tensor scaled by 1 +/- amplitude, the sign by its name."""
    if amplitude == 0.0 or not tensor.is_floating_point():
        return tensor
    sign = 1.0 if zlib.crc32(name.encode()) & 1 else -1.0
    return (tensor.float() * (1.0 + sign * amplitude)).to(tensor.dtype)


class Sender:
    """Rank 0 of the weight-update group, the server its rank 1: Miles's UpdateWeightFromDistributed."""

    def __init__(self, server: Server) -> None:
        # as the server's own rank joins: a group of its own, with no default group in this process
        from sglang.srt.utils import init_custom_process_group

        self.server = server
        with socket.socket() as sock:
            sock.bind(("", 0))
            port = sock.getsockname()[1]
        joined: dict = {}

        def join():
            joined["reply"] = server.post(
                "init_weights_update_group",
                {
                    "master_address": "127.0.0.1",
                    "master_port": port,
                    "rank_offset": 1,
                    "world_size": 2,
                    "group_name": GROUP,
                    "backend": "nccl",
                },
            )

        thread = threading.Thread(target=join)
        thread.start()
        self.group = init_custom_process_group(
            backend="nccl", init_method=f"tcp://127.0.0.1:{port}", world_size=2, rank=0, group_name=GROUP
        )
        thread.join()
        if not joined.get("reply", {}).get("success"):
            raise RuntimeError(f"init_weights_update_group failed: {joined.get('reply')}")

    def update(self, named, amplitude: float) -> dict:
        """One weight-update session of the whole checkpoint, the server paused in place around it."""
        import torch
        import torch.distributed as dist

        start, calls = time.time(), []
        self.server.post("pause_generation", {"mode": "in_place"})
        calls.append(("begin_weight_update", self.server.post("begin_weight_update", {"selector": "all"})))
        sent = 0
        for bucket in buckets(named):
            tensors = [perturbed(name, t, amplitude).contiguous() for name, t in bucket]
            reply: dict = {}

            def receive(bucket=bucket, tensors=tensors, reply=reply):
                reply["reply"] = self.server.post(
                    "update_weights_from_distributed",
                    {
                        "names": [name for name, _ in bucket],
                        "dtypes": [str(t.dtype).replace("torch.", "") for t in tensors],
                        "shapes": [list(t.shape) for t in tensors],
                        "group_name": GROUP,
                        "flush_cache": False,
                        "selector": "all",
                    },
                )

            thread = threading.Thread(target=receive)
            thread.start()
            for handle in [dist.broadcast(t, 0, group=self.group, async_op=True) for t in tensors]:
                handle.wait()
            thread.join()
            calls.append(("update_weights_from_distributed", reply.get("reply")))
            sent += len(tensors)
            del tensors
        torch.cuda.synchronize()
        calls.append(("end_weight_update", self.server.post("end_weight_update", {})))
        self.server.post("continue_generation", {})
        failed = [f"{call}: {reply}" for call, reply in calls if not (reply or {}).get("success")]
        return {"tensors": sent, "seconds": round(time.time() - start, 2), "failed_calls": failed}

    def close(self) -> None:
        import torch.distributed as dist

        try:
            self.server.post("destroy_weights_update_group", {"group_name": GROUP})
        finally:
            dist.destroy_process_group(self.group)


def score(server: Server, prompts: list[list[int]]) -> list[list[float]]:
    """The log-probability of every prompt token but the first, teacher-forced, one request at a time."""
    server.flush_cache()
    scores = []
    for prompt in prompts:
        reply = server.generate(
            {
                "input_ids": prompt,
                "sampling_params": {"max_new_tokens": 1, "temperature": 0},
                "return_logprob": True,
                "logprob_start_len": 0,
            }
        )
        rows = reply["meta_info"]["input_token_logprobs"]
        values = [row[0] for row in rows if row[0] is not None]
        if len(values) < len(prompt) - 1:
            raise RuntimeError(f"{len(values)} input logprobs for a prompt of {len(prompt)} tokens")
        scores.append(values[-(len(prompt) - 1) :])
    return scores


def diff(a: list[list[float]], b: list[list[float]]) -> dict:
    """|a - b| a token, and the signed difference's mean (bias) with its standard error."""
    signed = [x - y for row_a, row_b in zip(a, b) for x, y in zip(row_a, row_b)]
    n = len(signed)
    bias = sum(signed) / n
    sem = (sum((d - bias) ** 2 for d in signed) / max(n - 1, 1) / n) ** 0.5
    return {
        "mean": sum(abs(d) for d in signed) / n,
        "max": max(abs(d) for d in signed),
        "bias": bias,
        "sem": sem,
        "tokens": n,
    }


class InFlight:
    """One greedy request of INFLIGHT_TOKENS tokens, streamed, so that the gate knows how far it is."""

    def __init__(self, server: Server, prompt: list[int]) -> None:
        self.tokens, self.error = 0, None
        # the generated tokens' (logprob, id) as the stream reports them: whole so far, or a chunk's own
        self._whole, self._pieces = [], []
        self._payload = {
            "input_ids": prompt,
            "sampling_params": {"max_new_tokens": INFLIGHT_TOKENS, "temperature": 0, "ignore_eos": True},
            "return_logprob": True,
            "stream": True,
        }
        self._url = f"{server.url}/generate"
        self._thread = threading.Thread(target=self._run)
        self._thread.start()

    def _run(self) -> None:
        import requests

        try:
            with requests.post(self._url, json=self._payload, stream=True, timeout=3600) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line.startswith(b"data:") or line.endswith(b"[DONE]"):
                        continue
                    chunk = json.loads(line[5:])
                    if "error" in chunk:
                        raise RuntimeError(str(chunk["error"]))
                    self.tokens = chunk["meta_info"]["completion_tokens"]
                    rows = chunk["meta_info"].get("output_token_logprobs") or []
                    self._whole = rows
                    self._pieces.extend(rows)
        except Exception as e:  # reported by the gate, which owns the verdict
            self.error = repr(e)

    def wait_tokens(self, tokens: int) -> int:
        while self.tokens < tokens and self._thread.is_alive():
            time.sleep(0.02)
        return self.tokens

    def result(self) -> dict:
        self._thread.join()
        rows = self._whole if len(self._whole) == self.tokens else self._pieces
        if len(rows) != self.tokens and self.error is None:
            self.error = f"{len(rows)} output logprobs for {self.tokens} tokens"
        return {
            "tokens": self.tokens,
            "error": self.error,
            "logprobs": [row[0] for row in rows],
            "ids": [row[1] for row in rows],
        }


def rescored(server: Server, prompt: list[int], flight: dict, at_pause: int) -> dict:
    """The log-probabilities a request reported for its own tokens against those tokens scored afresh, before and
    after the pause."""
    fresh = score(server, [prompt + flight["ids"]])[0][-len(flight["ids"]) :]
    reported = flight["logprobs"]
    return {
        "before_pause": diff([reported[:at_pause]], [fresh[:at_pause]]),
        "after_pause": diff([reported[at_pause:]], [fresh[at_pause:]]),
    }


def run_arm(args, arm: str, named, prompts) -> dict:
    work = Path(args.work_dir) / f"g1_{arm}"
    log = work / "server.log"
    server = Server(
        args.model_path,
        log,
        aklr_env(arm == "on", work, aiter_mode=args.aiter_mode),
        gpu=args.server_gpu,
        extra_args=tuple(args.server_arg),
    )
    result: dict = {"arm": arm, "log": str(log), "rounds": []}
    try:
        result["startup_seconds"] = round(server.wait_ready(), 1)
        sender = Sender(server)
        result["rounds"].append({"round": "startup", "amplitude": 0.0, "scores": score(server, prompts)})
        result["noise"] = diff(score(server, prompts), result["rounds"][0]["scores"])

        server.flush_cache()
        request = InFlight(server, prompts[0])
        at_pause = request.wait_tokens(PAUSE_AFTER_TOKENS)
        update = sender.update(named, 0.0)
        flight = request.result()
        result["inflight"] = {
            "tokens_at_pause": at_pause,
            "tokens": flight["tokens"],
            "wanted": INFLIGHT_TOKENS,
            "error": flight["error"],
        }
        if flight["error"] is None and 0 < at_pause < flight["tokens"]:
            result["inflight"]["reported_vs_rescored"] = rescored(server, prompts[0], flight, at_pause)
        result["rounds"].append(
            {
                "round": "update0_identity_inflight",
                "amplitude": 0.0,
                "update": update,
                "scores": score(server, prompts),
            }
        )
        for index, amplitude in enumerate((*AMPLITUDES, 0.0), start=1):
            update = sender.update(named, amplitude)
            name = f"update{index}_" + (f"scaled_{amplitude}" if amplitude else "restored")
            result["rounds"].append(
                {"round": name, "amplitude": amplitude, "update": update, "scores": score(server, prompts)}
            )
        sender.close()
    finally:
        server.stop()
    result["evidence"] = read_evidence(log)
    return result


def verdict(arms: dict) -> dict:
    checks: dict[str, dict] = {}

    def check(name: str, passed: bool, **detail) -> None:
        checks[name] = {"pass": bool(passed), **detail}

    on, off, again = arms["on"], arms["off"], arms["off2"]
    evidence, rounds = on["evidence"], on["rounds"]
    updates = [r["update"] for r in rounds if "update" in r]
    epochs = evidence["weight_epochs"]
    loaders = sorted({e["with_weight_loader"] for e in epochs})
    check(
        "1_no_error_hooks_and_weight_loader",
        not any(u["failed_calls"] for u in updates)
        and evidence["failure_lines"] == 0
        and evidence["hooks"] > 0
        and [e["epoch"] for e in epochs] == [1, 2, 3, 4]
        and len(loaders) == 1
        and loaders[0] > 0,
        hooks=evidence["hooks"],
        failed_calls=[c for u in updates for c in u["failed_calls"]],
        failure_lines=evidence["failure_lines"],
        weight_epochs=epochs,
    )
    start, noise = rounds[0]["scores"], on["noise"]["mean"]
    shifts = {r["round"]: diff(r["scores"], start) for r in rounds[1:]}
    check(
        "2_scores_follow_the_weights",
        all(shifts[r["round"]]["mean"] > max(MIN_SHIFT, 2 * noise) for r in rounds if r["amplitude"])
        and all(
            shifts[r["round"]]["mean"] <= 1.25 * noise + MAX_DIFF for r in rounds[1:] if not r["amplitude"]
        ),
        mean_abs_dlogprob_vs_startup={name: d["mean"] for name, d in shifts.items()},
        max_abs_dlogprob_vs_startup={name: d["max"] for name, d in shifts.items()},
        noise_mean_abs_dlogprob=noise,
    )
    between = {a["round"]: diff(a["scores"], b["scores"]) for a, b in zip(rounds, off["rounds"])}
    native = {a["round"]: diff(a["scores"], b["scores"]) for a, b in zip(again["rounds"], off["rounds"])}
    check(
        "3_same_scores_as_aklr_off",
        all(
            between[r]["mean"] <= 1.25 * native[r]["mean"] + MAX_DIFF
            and abs(between[r]["bias"]) <= MAX_DIFF + 3 * (between[r]["sem"] + native[r]["sem"])
            for r in between
        ),
        on_vs_off={r: {k: d[k] for k in ("mean", "bias", "sem", "max")} for r, d in between.items()},
        off2_vs_off={r: {k: d[k] for k in ("mean", "bias", "sem", "max")} for r, d in native.items()},
        noise_mean_abs_dlogprob={n: a["noise"]["mean"] for n, a in arms.items()},
        tokens=next(iter(between.values()))["tokens"],
    )
    flight = on["inflight"]
    kept = flight.get("reported_vs_rescored")
    check(
        "4_inflight_state_kept",
        flight["error"] is None
        and flight["tokens"] == flight["wanted"]
        and 0 < flight["tokens_at_pause"] < flight["wanted"]
        and kept is not None
        and kept["after_pause"]["mean"] <= 1.25 * kept["before_pause"]["mean"] + MAX_DIFF,
        aklr_on=flight,
        aklr_off=off["inflight"],
        aklr_off2=again["inflight"],
    )
    return checks


def main() -> int:
    args = parse_args()
    # before torch: this process is the sender, on its own GPU
    os.environ["HIP_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"] = args.sender_gpu
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    prompts = load_prompts(args.data, tokenizer, NUM_PROMPTS)
    named = load_checkpoint(args.model_path)
    arms = {}
    for arm in ARMS:
        print(f"[g1] arm {arm} ...", flush=True)
        arms[arm] = run_arm(args, arm, named, prompts)
    checks = verdict(arms)
    passed = all(c["pass"] for c in checks.values())
    for arm in arms.values():
        for r in arm["rounds"]:
            r["scored_tokens"] = sum(len(row) for row in r.pop("scores"))
    write_json(
        args.out_json,
        {
            "gate": "G1_weight_reload",
            "pass": passed,
            "checks": checks,
            "thresholds": {"max_diff": MAX_DIFF, "min_shift": MIN_SHIFT, "amplitudes": AMPLITUDES},
            "arms": arms,
            "tensors_sent_per_update": len(named),
            "model_path": args.model_path,
        },
    )
    print(json.dumps({"gate": "G1", "pass": passed, "checks": {k: v["pass"] for k, v in checks.items()}}))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
