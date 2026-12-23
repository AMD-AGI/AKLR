#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Gate G1 (weight reload round trip): AKLR under online weight updates, as Miles's fully async rollouts do them.

For each arm (AKLR off, AKLR off a second time, AKLR on) one TP1 SGLang server is started on --server-gpu and this
process, the trainer's stand-in on --sender-gpu, pushes the whole checkpoint to it four times over the path Miles
uses:

    pause_generation(mode="in_place") -> begin_weight_update -> update_weights_from_distributed (buckets,
    torch.distributed broadcast from rank 0) -> end_weight_update -> continue_generation

    update 0  the checkpoint itself, while one greedy request is in flight (its KV and GDN state must survive)
    update 1  every float tensor scaled by 1 +/- AMPLITUDES[0] (the sign by the tensor's name)
    update 2  the same with AMPLITUDES[1]
    update 3  the checkpoint again (the round trip)

After each update the server scores the same prompts (teacher-forced log-probabilities of every prompt token, one
prompt a request on a flushed cache), so arms and rounds are compared token by token.

SGLang's BF16 forward of this model is not repeatable token for token: the same prompt scored twice on one server
differs by about 0.08 nat a token on average (median 0.016), and two servers differ as much or more. So nothing
here is compared with a fixed tolerance alone: the prompts are scored twice at start-up (an arm's own noise), and
the second AKLR-off arm gives, round by round, what two servers of the same code differ by. The gate passes when,
on the AKLR arm:

    1. no call failed, the server log has no traceback, AKLR hooked N > 0 functions and logged one weight epoch per
       update, each with the same number of parameters that keep a weight_loader (and that number is not 0);
    2. the scores follow the weights: they move after updates 1 and 2 (mean |d logprob| above --min-shift and above
       twice the arm's noise), and are back at the start-up scores after updates 0 and 3 (no further than 1.25
       times the noise plus --max-diff);
    3. after every update the scores are as close to the AKLR-off arm's as the second AKLR-off arm's are (mean
       |d logprob| within 1.25 times theirs plus --max-diff, and no bias: the mean signed difference within
       --max-diff plus three standard errors of theirs and its own);
    4. the in-flight request of update 0 finishes with all its tokens, and the log-probabilities it reported for
       the tokens it generated after the pause are those of the same tokens scored afresh (as close as the ones
       before the pause, within 1.25 times plus --max-diff): a cleared KV or GDN state would show there.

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
from rl_e2e.gates.gate_common import Server, aklr_env, load_prompts, read_evidence, write_json

AMPLITUDES = (0.05, 0.10)
GROUP = "g1_weight_reload"
BUCKET_BYTES = 2 << 30


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--data", required=True, help="jsonl with a 'prompt' field (dapo-math-17k)")
    parser.add_argument("--work-dir", required=True, help="server logs, AKLR export and caches")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--server-gpu", type=int, default=0)
    parser.add_argument("--sender-gpu", type=int, default=1)
    parser.add_argument("--port", type=int, default=30099)
    parser.add_argument("--num-prompts", type=int, default=16)
    parser.add_argument("--inflight-tokens", type=int, default=384)
    parser.add_argument("--pause-after-tokens", type=int, default=64)
    parser.add_argument(
        "--max-diff", type=float, default=0.008, help="mean |d logprob| between arms / round trip"
    )
    parser.add_argument(
        "--min-shift", type=float, default=0.05, help="mean |d logprob| a perturbation must cause"
    )
    parser.add_argument(
        "--skip", default="visual", help="comma-separated substrings of tensor names not sent"
    )
    parser.add_argument("--arms", default="off,off2,on")
    parser.add_argument("--aklr-disable", default="")
    parser.add_argument("--server-arg", action="append", default=[], metavar="ARG",
                        help="an argument of every arm's sglang.launch_server, as --server-arg=--max-mamba-cache-size "
                             "--server-arg=1119 (a pruned model's state pool at the full model's size)")  # fmt: skip
    parser.add_argument(
        "--measured-dir",
        default="",
        help="AKLR_MEASURED_DIR of the AKLR-on arm (validate's schemas/ of L1a's run)",
    )
    parser.add_argument(
        "--aiter-mode",
        default="image",
        choices=("image", "stack", "capture"),
        help="image: AKLR_AITER_PLUGIN unset; stack: 1 (the stack AITER must be importable)",
    )
    return parser.parse_args()


def load_checkpoint(model_path: str, skip: tuple[str, ...]):
    """Every tensor of the HF checkpoint on the sender's GPU, by the names sglang's load_weights takes."""
    from safetensors.torch import load_file

    tensors = {}
    for shard in sorted(Path(model_path).glob("*.safetensors")):
        tensors.update(load_file(str(shard), device="cuda"))
    named = [(name, t) for name, t in sorted(tensors.items()) if not any(s in name for s in skip)]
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


def flush(server: Server) -> None:
    """Drop the prefix cache: what it holds was computed under the weights of an earlier round."""
    import requests

    response = requests.post(f"{server.url}/flush_cache?timeout=60", timeout=180)
    if response.status_code != 200:
        raise RuntimeError(f"/flush_cache -> {response.status_code}: {response.text[:500]}")


def score(server: Server, prompts: list[list[int]]) -> list[list[float]]:
    """The log-probability of every prompt token but the first, teacher-forced: one prompt a request, one request
    at a time, on a flushed cache."""
    flush(server)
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
    """|a - b| a token (mean, max), and the signed difference's mean (bias) with its standard error."""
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
    """One greedy request of a fixed length, streamed, so that the gate knows how far it is."""

    def __init__(self, server: Server, prompt: list[int], tokens: int) -> None:
        self.tokens, self.text, self.error, self.wanted = 0, "", None, tokens
        # the generated tokens' (logprob, id) as the stream reports them: whole so far, or a chunk's own
        self._whole, self._pieces = [], []
        self._payload = {
            "input_ids": prompt,
            "sampling_params": {"max_new_tokens": tokens, "temperature": 0, "ignore_eos": True},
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
                    self.text = chunk.get("text", self.text)
                    self.tokens = chunk["meta_info"]["completion_tokens"]
                    rows = chunk["meta_info"].get("output_token_logprobs") or []
                    self._whole = rows
                    self._pieces.extend(rows)
        except Exception as e:  # reported by the gate, which owns the verdict
            self.error = repr(e)

    def wait_tokens(self, tokens: int, timeout: float = 600.0) -> int:
        start = time.time()
        while self.tokens < tokens and self._thread.is_alive() and time.time() - start < timeout:
            time.sleep(0.02)
        return self.tokens

    def result(self) -> dict:
        self._thread.join()
        rows = self._whole if len(self._whole) == self.tokens else self._pieces
        if len(rows) != self.tokens and self.error is None:
            self.error = f"{len(rows)} output logprobs for {self.tokens} tokens"
        return {
            "tokens": self.tokens,
            "wanted": self.wanted,
            "text": self.text,
            "error": self.error,
            "logprobs": [row[0] for row in rows],
            "ids": [row[1] for row in rows],
        }


def rescored(server: Server, prompt: list[int], flight: dict, at_pause: int) -> dict:
    """The log-probabilities a request reported for its own tokens against those tokens scored afresh after it
    (teacher-forced, flushed cache), before and after the pause."""
    fresh = score(server, [prompt + flight["ids"]])[0][-len(flight["ids"]) :]
    reported = flight["logprobs"]
    return {
        "before_pause": diff([reported[:at_pause]], [fresh[:at_pause]]),
        "after_pause": diff([reported[at_pause:]], [fresh[at_pause:]]),
    }


def run_arm(args, arm: str, named, prompts) -> dict:
    work = Path(args.work_dir) / f"g1_{arm}"
    work.mkdir(parents=True, exist_ok=True)
    log = work / "server.log"
    server = Server(
        args.model_path,
        log,
        aklr_env(
            arm.startswith("on"),
            work,
            disable=args.aklr_disable,
            measured_dir=args.measured_dir,
            aiter_mode=args.aiter_mode,
        ),
        gpu=args.server_gpu,
        port=args.port,
        extra_args=tuple(args.server_arg),
    )
    result: dict = {"arm": arm, "log": str(log), "rounds": []}
    sender = None
    try:
        result["startup_seconds"] = round(server.wait_ready(), 1)
        sender = Sender(server)
        result["rounds"].append({"round": "startup", "amplitude": 0.0, "scores": score(server, prompts)})
        result["noise"] = diff(score(server, prompts), result["rounds"][0]["scores"])
        flush(server)
        reference = InFlight(server, prompts[0], args.inflight_tokens).result()

        flush(server)
        inflight = InFlight(server, prompts[0], args.inflight_tokens)
        at_pause = inflight.wait_tokens(args.pause_after_tokens)
        update = sender.update(named, 0.0)
        paused = inflight.result()
        prefix = next(
            (i for i, (a, b) in enumerate(zip(reference["text"], paused["text"])) if a != b),
            min(len(reference["text"]), len(paused["text"])),
        )
        result["inflight"] = {
            "tokens_at_pause": at_pause,
            "tokens": paused["tokens"],
            "wanted": paused["wanted"],
            "error": paused["error"] or reference["error"],
            "same_text_as_unpaused": paused["text"] == reference["text"],
            "common_prefix_chars": prefix,
            "chars": len(reference["text"]),
        }
        if result["inflight"]["error"] is None and 0 < at_pause < paused["tokens"]:
            result["inflight"]["reported_vs_rescored"] = rescored(server, prompts[0], paused, at_pause)
            result["inflight"]["unpaused_reported_vs_rescored"] = rescored(
                server, prompts[0], reference, at_pause
            )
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
    except Exception as e:
        result["error"] = repr(e)
    finally:
        if sender is not None:
            try:
                sender.close()
            except Exception as e:
                result.setdefault("error", repr(e))
        server.stop()
    result["evidence"] = read_evidence(log)
    return result


def verdict(args, arms: dict) -> dict:
    on, off, again = arms.get("on"), arms.get("off"), arms.get("off2")
    checks: dict[str, dict] = {}

    def check(name: str, passed: bool, **detail) -> None:
        checks[name] = {"pass": bool(passed), **detail}

    def ran(arm) -> bool:
        return arm is not None and "error" not in arm and len(arm["rounds"]) == 5

    if not ran(on):
        check("ran", False, error=(on or {}).get("error", "the AKLR arm did not run"))
        return checks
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
        all(shifts[r["round"]]["mean"] > max(args.min_shift, 2 * noise) for r in rounds if r["amplitude"])
        and all(
            shifts[r["round"]]["mean"] <= 1.25 * noise + args.max_diff
            for r in rounds[1:]
            if not r["amplitude"]
        ),
        mean_abs_dlogprob_vs_startup={name: d["mean"] for name, d in shifts.items()},
        max_abs_dlogprob_vs_startup={name: d["max"] for name, d in shifts.items()},
        noise_mean_abs_dlogprob=noise,
    )
    if not ran(off) or not ran(again):
        missing = "the AKLR-off arm" if not ran(off) else "the second AKLR-off arm"
        check("3_same_scores_as_aklr_off", False, error=f"{missing} did not run")
        check("4_inflight_state_kept", False, error=f"{missing} did not run")
        return checks
    between = {a["round"]: diff(a["scores"], b["scores"]) for a, b in zip(rounds, off["rounds"])}
    native = {a["round"]: diff(a["scores"], b["scores"]) for a, b in zip(again["rounds"], off["rounds"])}
    check(
        "3_same_scores_as_aklr_off",
        all(
            between[r]["mean"] <= 1.25 * native[r]["mean"] + args.max_diff
            and abs(between[r]["bias"]) <= args.max_diff + 3 * (between[r]["sem"] + native[r]["sem"])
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
        and kept["after_pause"]["mean"] <= 1.25 * kept["before_pause"]["mean"] + args.max_diff,
        aklr_on=flight,
        aklr_off=off["inflight"],
        aklr_off2=again["inflight"],
    )
    return checks


def main() -> int:
    args = parse_args()
    # before torch: this process is the sender, on its own GPU
    os.environ["HIP_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"] = str(args.sender_gpu)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    prompts = load_prompts(args.data, tokenizer, args.num_prompts)
    named = load_checkpoint(args.model_path, tuple(s for s in args.skip.split(",") if s))
    print(f"[g1] {len(named)} tensors on the sender, {len(prompts)} prompts", flush=True)
    arms = {}
    for arm in args.arms.split(","):
        print(f"[g1] arm {arm} ...", flush=True)
        arms[arm] = run_arm(args, arm, named, prompts)
        print(
            f"[g1] arm {arm}: {arms[arm].get('error', 'ran')}; evidence hooks={arms[arm]['evidence']['hooks']}"
        )
    checks = verdict(args, arms)
    passed = all(c["pass"] for c in checks.values())
    # the raw scores stay in the work dir, their summary goes to the result
    write_json(
        Path(args.work_dir) / "g1_scores.json",
        {name: {r["round"]: r["scores"] for r in arm["rounds"]} for name, arm in arms.items()},
    )
    for arm in arms.values():
        for r in arm["rounds"]:
            r["scored_tokens"] = sum(len(row) for row in r.pop("scores"))
    write_json(
        args.out_json,
        {
            "gate": "G1_weight_reload",
            "pass": passed,
            "checks": checks,
            "thresholds": {"max_diff": args.max_diff, "min_shift": args.min_shift, "amplitudes": AMPLITUDES},
            "arms": arms,
            "tensors_sent_per_update": len(named),
            "model_path": args.model_path,
        },
    )
    print(json.dumps({"gate": "G1", "pass": passed, "checks": {k: v["pass"] for k, v in checks.items()}}))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
