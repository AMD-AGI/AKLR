# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Starts and stops the server of a configuration, with AKLR off or on."""

import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path

from huggingface_hub import snapshot_download
from task import BenchmarkError, Config, ServerConfig

from aklr.core.platform.device import machine

HOST = "127.0.0.1"
_LAUNCH_COMMANDS = {
    "sglang": [sys.executable, "-m", "sglang.launch_server", "--model-path"],
    "vllm": [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve"],
}
# By default each process starts as many threads as the machine has cores. With several servers at once that
# exceeds the container's limit, and they crash.
_THREAD_LIMITS = {"OMP_NUM_THREADS": "16", "RAYON_NUM_THREADS": "16"}
_READY_TIMEOUT_S = 7200
_STOP_TIMEOUT_S = 120
_FREE_TIMEOUT_S = 300
_READERS = 24  # files read at a time
# When a plugin fails to load, the framework may only log it and serve without it.
_AKLR_FAILURE = re.compile(r"Failed to (load|execute general) plugin:? aklr\b.*")


def check_machine(config: Config) -> None:
    """Raises if this is another type of machine than the configuration's."""
    if (here := machine(0).lower()) != config.machine:
        raise BenchmarkError(f"the configuration is for {config.machine}, but this machine is {here}")


def first_gpus_of_servers(config: Config, server: ServerConfig) -> list[int]:
    """The first GPU of each server, for as many servers as fit on the GPUs at once."""
    at_once = len(config.gpu_ids) // server.gpus
    if at_once == 0:
        raise BenchmarkError(f"the server needs {server.gpus} GPUs, but only {config.gpu_ids} are given")
    return config.gpu_ids[:: server.gpus][:at_once]


@contextmanager
def serve(config: Config, server: ServerConfig, *, first_gpu: int, aklr: bool, log: Path) -> Iterator[int]:
    """Starts a server on the GPUs from first_gpu on, yields its port once it is ready, and stops it."""
    _wait_until_free(range(first_gpu, first_gpu + server.gpus))
    _read_into_memory(config.weights)
    with socket.socket() as probe:
        probe.bind((HOST, 0))
        port = probe.getsockname()[1]
    command = [*_LAUNCH_COMMANDS[config.framework], config.weights, *shlex.split(server.server_args)]
    command += [*shlex.split(server.aklr_args if aklr else ""), "--host", HOST, "--port", str(port)]
    env = os.environ | _THREAD_LIMITS | server.env | (server.aklr_env if aklr else {})
    env["AKLR_PLUGIN"] = str(int(aklr))
    if config.framework == "sglang":  # it uses the GPU's number to pick the CPU cores near it
        command += ["--base-gpu-id", str(first_gpu)]
    else:
        env["HIP_VISIBLE_DEVICES"] = ",".join(map(str, range(first_gpu, first_gpu + server.gpus)))
    with log.open("w") as output:
        # its own session, so that all its processes can be stopped together
        process = subprocess.Popen(
            command, env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True
        )
    try:
        _wait_until_ready(process, port, log)
        if aklr and (failed := _AKLR_FAILURE.search(log.read_text(errors="replace"))):
            raise BenchmarkError(f"the server runs without AKLR, see {log.name}: {failed.group()}")
        yield port
    finally:
        _stop(process)


def _wait_until_free(gpus: range) -> None:
    """A server that has just stopped frees its memory late, and the next one would get less of it."""
    deadline = time.monotonic() + _FREE_TIMEOUT_S
    while busy := sorted(_busy_gpus() & set(gpus)):
        if time.monotonic() > deadline:
            raise BenchmarkError(f"GPUs {busy} are in use; free them or choose others with --gpu-ids")
        time.sleep(2)


def _busy_gpus() -> set[int]:
    shown = subprocess.check_output(["amd-smi", "metric", "--mem-usage", "--json"], text=True)
    gpus = json.loads(shown)["gpu_data"]
    # An idle GPU has a few hundred MB in use.
    used = {gpu["gpu"]: gpu["mem_usage"] for gpu in gpus}
    return {gpu for gpu, mem in used.items() if mem["used_vram"]["value"] > 0.01 * mem["total_vram"]["value"]}


def _read_into_memory(weights: str) -> None:
    """The framework itself reads the weights slowly from a network disk, for up to an hour. Once they have
    been read, the system keeps them in memory, unless a server needed the room.
    """
    files = list(Path(snapshot_download(weights, local_files_only=True)).glob("*.safetensors"))
    with ThreadPoolExecutor(_READERS) as pool:
        list(pool.map(_read, files))


def _read(file: Path) -> None:
    buffer = bytearray(16 << 20)
    with file.open("rb", buffering=0) as opened:
        while opened.readinto(buffer):
            pass


def _wait_until_ready(process: subprocess.Popen[bytes], port: int, log: Path) -> None:
    deadline = time.monotonic() + _READY_TIMEOUT_S
    while not _is_healthy(port):
        if process.poll() is not None:
            raise BenchmarkError(f"the server exited with code {process.returncode}, see {log.name}")
        if time.monotonic() > deadline:
            raise BenchmarkError(f"the server was not ready after {_READY_TIMEOUT_S} s, see {log.name}")
        time.sleep(2)


def _is_healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://{HOST}:{port}/health", timeout=10) as response:
            return response.status == 200
    except OSError:  # URLError is one
        return False


def _stop(process: subprocess.Popen[bytes]) -> None:
    """Stops the server with all its processes. Some may be left when the server itself has crashed."""
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
        with suppress(subprocess.TimeoutExpired):
            process.wait(_STOP_TIMEOUT_S)
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()
