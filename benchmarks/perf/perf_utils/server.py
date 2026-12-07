# SPDX-License-Identifier: MIT
"""Start, poll and stop a serving process and its client, and wait for idle GPUs."""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request

# The runner's settings that change how the server runs, over the image's defaults: published as they are.
TUNING_ENV = (
    # The SaFE pod turns this off: the image's default binds CPUs the pod lacks.
    "SGLANG_SET_CPU_AFFINITY",
)

INFRA_ENV = (
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "LD_LIBRARY_PATH",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "HF_TOKEN",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HF_HUB_OFFLINE",
    "HF_DATASETS_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "XDG_CACHE_HOME",
    "PIP_CACHE_DIR",
    "UV_CACHE_DIR",
    "AITER_JIT_DIR",
    "GPU_ARCHS",
    "FLYDSL_RUNTIME_CACHE_DIR",
    "FLYDSL_AUTOTUNE_CACHE_DIR",
    "TRITON_CACHE_DIR",
    "AKLR_KERNEL_CACHE_DIR",
    *TUNING_ENV,
)


def execution_env(image_defaults: dict[str, str] | None = None) -> dict[str, str]:
    """Use verified image defaults only when explicitly requested by the server."""
    return {
        **(image_defaults or {}),
        **{name: os.environ[name] for name in INFRA_ENV if name in os.environ},
    }


def http_ok(url: str, timeout: float = 10.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status < 400
    except (urllib.error.URLError, OSError):
        return False


def wait_ready(base_url: str, server: subprocess.Popen, timeout_s: float, interval_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"server exited with code {server.returncode} before ready")
        if http_ok(f"{base_url}/health") and http_ok(f"{base_url}/v1/models"):
            return
        time.sleep(min(interval_s, max(0, deadline - time.monotonic())))
    raise RuntimeError(f"server not ready after {timeout_s:.0f} s")


class CleanupError(RuntimeError):
    """A child process could not be stopped or its GPUs freed; the sweep must abort."""


GPU_IDLE_TIMEOUT_S = 300

GPU_IDLE_POLL_S = 5


def vram_used_percent() -> dict[int, int]:
    """Whole-percent VRAM use of every GPU amd-smi lists, as rocm-smi's VRAM% reports it."""
    try:
        done = subprocess.run(
            [shutil.which("amd-smi") or "/opt/rocm/bin/amd-smi", "metric", "--mem-usage", "--json"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise CleanupError(f"amd-smi could not run: {type(error).__name__}: {error}") from error
    if done.returncode:
        raise CleanupError(f"amd-smi exited with code {done.returncode}: {done.stderr.strip()[:200]}")
    text = done.stdout
    starts = [index for index in (text.find("["), text.find("{")) if index >= 0]
    try:
        data = json.loads(text[min(starts) :]) if starts else None
        gpus = data.get("gpu_data") if isinstance(data, dict) else data
        usage = {}
        for gpu in gpus:
            memory = gpu["mem_usage"]
            used, total = float(memory["used_vram"]["value"]), float(memory["total_vram"]["value"])
            usage[int(gpu["gpu"])] = int(used * 100 // total)
    except (ValueError, KeyError, TypeError, ZeroDivisionError) as error:
        raise CleanupError(f"amd-smi memory usage is unreadable: {type(error).__name__}: {error}") from error
    if not usage:
        raise CleanupError("amd-smi listed no GPUs")
    return usage


def wait_gpus_idle(timeout_s: float = GPU_IDLE_TIMEOUT_S, poll_s: float = GPU_IDLE_POLL_S) -> float:
    """Wait until every GPU's VRAM use reads 0%; servers such as HiCache free memory late."""
    began = time.monotonic()
    while True:
        busy = {gpu: percent for gpu, percent in sorted(vram_used_percent().items()) if percent}
        waited = time.monotonic() - began
        if not busy:
            return waited
        if waited >= timeout_s:
            listed = ", ".join(f"GPU{gpu} {percent}%" for gpu, percent in busy.items())
            raise CleanupError(f"GPU VRAM still in use after {timeout_s:.0f} s: {listed}")
        time.sleep(min(poll_s, max(0, timeout_s - waited)))


def stop(server: subprocess.Popen, grace_s: float = 120) -> None:
    """Stop the process group even if its leader has exited."""
    deadline = time.monotonic() + grace_s
    try:
        try:
            os.killpg(server.pid, signal.SIGTERM)
            while time.monotonic() < deadline:
                server.poll()
                os.killpg(server.pid, 0)
                time.sleep(min(0.1, max(0, deadline - time.monotonic())))
            os.killpg(server.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        server.wait()
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        raise CleanupError(
            f"Could not stop process group {server.pid}: {type(error).__name__}: {error}"
        ) from error


def run_client(
    command: list[str],
    *,
    timeout: float,
    server: subprocess.Popen | None = None,
    health_url: str | None = None,
    health_poll_s: float = 30.0,
    health_timeout_s: float = 30.0,
    max_health_failures: int = 6,
    **kwargs,
) -> int:
    """Stop the client's process group on exit, timeout, or unhealthy server."""
    process = subprocess.Popen(command, start_new_session=True, **kwargs)
    try:
        if server is None and health_url is None:
            return process.wait(timeout=timeout)
        deadline = time.monotonic() + timeout
        health_failures = 0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(command, timeout)
            try:
                return process.wait(timeout=min(health_poll_s, remaining))
            except subprocess.TimeoutExpired:
                pass
            if server is not None and server.poll() is not None:
                raise RuntimeError(f"server exited with code {server.returncode} while client was running")
            if health_url is not None:
                if http_ok(health_url, timeout=health_timeout_s):
                    health_failures = 0
                else:
                    health_failures += 1
                    if health_failures >= max_health_failures:
                        raise RuntimeError(
                            f"server health check {health_url} failed {health_failures} consecutive times "
                            "while client was running"
                        )
    finally:
        stop(process)


def available_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def port_free(port: int) -> bool:
    with socket.socket() as probe:
        return probe.connect_ex(("127.0.0.1", port)) != 0
