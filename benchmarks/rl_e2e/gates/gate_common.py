# SPDX-License-Identifier: MIT
"""What the single-server RL gates (gate_weight_reload.py, gate_routing_replay.py) and the rollout sweep share: an
arm's environment and server, and the lines AKLR logs:

    aklr hooks N sglang functions on sglang <version>                                (start-up, once per process)
    [aklr plugin] ... target=<hooked fn> ... result=<served|fallback> reason=<...>   (AKLR_TRACE=plugin, all)
    [aklr op] ... contract=<id> ... result=<served|fallback> ...                     (AKLR_TRACE=op, all)
    aklr weight epoch N (<where>): C callbacks, weight_loader on K of P parameters   (each weight update)

Nothing here imports torch: gate_weight_reload.py's weight sender picks its own GPU before it does.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

# The routes of a whole MoE block, and sglang's router. sglang records each layer's routed experts inside
# select_experts for the trainer's routing replay: with it on, neither may be AKLR's.
MOE_BLOCK_ROUTES = (
    "sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock.forward",
    "sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock._forward_router_experts",
)
SELECT_EXPERTS = "sglang.srt.layers.moe.topk.select_experts"
HOOKS = re.compile(r"aklr hooks (\d+) sglang functions on sglang ")
PLUGIN = re.compile(
    r"\[aklr plugin\] pid=\d+ framework=sglang target=(\S+) route=\S+ result=(\w+) reason=(\S+)"
)
OP = re.compile(
    r"\[aklr op\] pid=(\d+) contract=(\S+) scenario=(\S+) point=(.*?) result=(\w+) kernel=(\S+) reason=(\S+)"
)
EPOCH = re.compile(
    r"aklr weight epoch (\d+) \(\w+\): \d+ callbacks, weight_loader on (\d+) of \d+ parameters"
)
FAILURE = re.compile(
    r"Traceback \(most recent call last\)|CUDA out of memory|HIP out of memory|Segmentation fault"
)
# A warning SGLang logs with a traceback and carries on from: the server posts /freeze_gc to itself from a thread
# that races its own socket's bind, and may lose.
TOLERATED = "post-warmup freeze_gc failed"
RECORD = re.compile(r"\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d")
ACTOR = re.compile(r"\((\w+ pid=\d+)\)")


def count_failures(log: str) -> int:
    """The failure lines of a log, without the tolerated warning's: its traceback runs until the same process (the
    same Ray actor prefix, or the whole log without one) starts its next log record."""
    failures, tolerated = 0, set()
    for line in log.splitlines():
        actor = ACTOR.search(line)
        source = actor[1] if actor else ""
        if TOLERATED in line:
            tolerated.add(source)
            continue
        if RECORD.search(line):
            tolerated.discard(source)
        if source not in tolerated and FAILURE.search(line):
            failures += 1
    return failures


def aklr_env(enable: bool, work_dir: Path, *, trace: str = "all", measured_dir: str = "") -> dict[str, str]:
    """The environment of one arm. Off: the image's own plugins only, so an installed AKLR is not loaded. On:
    AKLR's plugin with its routes (SGLANG_PLUGINS alone hooks nothing), and AKLR as a provider of the stack AITER;
    measured_dir is AKLR_MEASURED_DIR."""
    env = {
        "SGLANG_USE_AITER": "1",
        # sglang's online MXFP4 conversion of the GDN projections drops weight_loader (sglang#56410)
        "SGLANG_ROCM_GDN_ONLINE_MXFP4": "0",
        "FLA_TILELANG": "0",
        "PYTHONUNBUFFERED": "1",
    }
    # the image's own plugin, in both arms: a comparison of the two then measures AKLR alone
    if not enable:
        env["SGLANG_PLUGINS"] = "sgl_amd_mono"
        return env
    cache = work_dir / "aklr_cache"
    env.update(
        SGLANG_PLUGINS="sgl_amd_mono,aklr",
        AKLR_SGLANG_PLUGIN="1",
        AKLR_AITER_PLUGIN="1",
        AKLR_KERNEL_CACHE_DIR=str(cache / "kernels"),
        FLYDSL_RUNTIME_CACHE_DIR=str(cache / "flydsl-runtime"),
        FLYDSL_AUTOTUNE_CACHE_DIR=str(cache / "flydsl-autotune"),
    )
    if trace:
        env["AKLR_TRACE"] = trace
    if measured_dir:
        env["AKLR_MEASURED_DIR"] = measured_dir
    return env


def holds_aklr(entry: str) -> bool:
    """Whether a PYTHONPATH entry is an AKLR checkout, or a directory of nothing but AKLR's dist-info. A site
    directory with other packages beside it is not: dropping it from one arm would change that arm's AITER."""
    path = Path(entry)
    if (path / "aklr" / "__init__.py").exists():
        return True
    try:
        names = [child.name for child in path.iterdir()]
    except OSError:
        return False
    return bool(names) and all(name.startswith("aklr-") and name.endswith(".dist-info") for name in names)


def arm_environ(env: dict[str, str]) -> dict[str, str]:
    """The whole environment of an arm's server: the caller's, less everything that would switch AKLR on or
    steer it, then the arm's own. An arm without AKLR also loses the PYTHONPATH entries that hold it, so that
    neither sglang's nor aiter's plugin discovery finds it."""
    full = {k: v for k, v in os.environ.items() if not k.startswith("AKLR_") and k != "SGLANG_PLUGINS"}
    if env.get("AKLR_SGLANG_PLUGIN") != "1" and "PYTHONPATH" not in env:
        kept = [e for e in full.pop("PYTHONPATH", "").split(os.pathsep) if e and not holds_aklr(e)]
        if kept:
            full["PYTHONPATH"] = os.pathsep.join(kept)
    return full | env


ENGINE_ARGS = (
    "--trust-remote-code --tp-size 1 --mem-fraction-static 0.85 --max-running-requests 128 "
    "--disable-shared-experts-fusion --host 127.0.0.1"
).split()


class Server:
    """One TP1 SGLang server on one GPU, as Miles starts a rollout engine."""

    # how often start-up is polled, and the pause after a stop
    poll_s = float(os.environ.get("RL_BENCH_SERVER_POLL_S", "5"))

    def __init__(
        self,
        model_path: str,
        log: Path,
        env: dict[str, str],
        *,
        gpu: int | str,
        port: int = 30099,
        routing_replay: bool = False,
    ) -> None:
        self.url, self.log = f"http://127.0.0.1:{port}", Path(log)
        self.log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "sglang.launch_server", "--model-path", model_path, *ENGINE_ARGS]
        cmd += ["--port", str(port), *(["--enable-return-routed-experts"] if routing_replay else [])]
        full_env = {**arm_environ(env), "HIP_VISIBLE_DEVICES": str(gpu), "CUDA_VISIBLE_DEVICES": str(gpu)}
        self._out = self.log.open("w")
        self._out.write("CMD: " + " ".join(cmd) + "\nENV: " + json.dumps(env, sort_keys=True) + "\n")
        self._out.flush()
        self.proc = subprocess.Popen(
            cmd, env=full_env, stdout=self._out, stderr=subprocess.STDOUT, start_new_session=True
        )

    def wait_ready(self, timeout: float = 2400.0) -> float:
        import urllib.error
        import urllib.request

        start = time.time()
        while time.time() - start < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"server exited with {self.proc.returncode} while starting; see {self.log}"
                )
            try:
                with urllib.request.urlopen(f"{self.url}/health_generate", timeout=30) as response:
                    if response.status == 200:
                        return time.time() - start
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(self.poll_s)
        raise TimeoutError(f"server not ready after {timeout:.0f} s; see {self.log}")

    def post(self, endpoint: str, payload: dict | None = None, timeout: float = 1800.0) -> dict | None:
        import requests

        response = requests.post(f"{self.url}/{endpoint}", json=payload or {}, timeout=timeout)
        if response.status_code != 200:
            raise RuntimeError(f"/{endpoint} -> {response.status_code}: {response.text[:2000]}")
        return response.json() if response.content else None

    def generate(self, payload: dict) -> dict:
        return self.post("generate", payload)

    def flush_cache(self) -> None:
        """Drop the prefix cache: what it holds is of an earlier round's weights, or skips the work asked for."""
        import requests

        response = requests.post(f"{self.url}/flush_cache?timeout=60", timeout=180)
        if response.status_code != 200:
            raise RuntimeError(f"/flush_cache -> {response.status_code}: {response.text[:500]}")

    def stop(self) -> None:
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self._out.close()
        time.sleep(self.poll_s)


def read_evidence(log: Path) -> dict:
    """AKLR's lines in a server's log: how many functions it hooked (None: no such line), what each hooked function
    and op was answered, the weight epochs; and the log's failures."""
    text = Path(log).read_text(errors="replace")
    routes: dict[str, dict[str, set]] = {}
    for target, result, reason in PLUGIN.findall(text):
        routes.setdefault(target, {}).setdefault(result, set()).add(reason)
    return {
        "hooks": max(map(int, HOOKS.findall(text)), default=None),
        "plugin_trace": {
            target: {result: sorted(reasons) for result, reasons in results.items()}
            for target, results in sorted(routes.items())
        },
        "routes_served": sorted(target for target, results in routes.items() if "served" in results),
        "ops_served": sorted(
            {contract for _, contract, _, _, result, *_ in OP.findall(text) if result == "served"}
        ),
        "weight_epochs": [
            {"epoch": int(epoch), "with_weight_loader": int(loaders)}
            for epoch, loaders in EPOCH.findall(text)
        ],
        "failure_lines": count_failures(text),
    }


def load_prompts(data: str, tokenizer, count: int) -> list[list[int]]:
    """The first ``count`` prompts of a jsonl dataset as chat-templated token ids."""
    prompts = []
    with open(data) as rows:
        for line in rows:
            if len(prompts) == count:
                break
            value = json.loads(line)["prompt"]
            messages = value if isinstance(value, list) else [{"role": "user", "content": str(value)}]
            prompts.append(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
    if len(prompts) < count:
        raise ValueError(f"{data} has {len(prompts)} prompts, {count} wanted")
    return [list(getattr(ids, "input_ids", ids)) for ids in prompts]
