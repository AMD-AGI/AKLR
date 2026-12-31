# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Contain one Codex CLI invocation and proxy its output.

The controller loads this source before Codex runs, then executes the captured
bytes from a sealed memfd under ``python -I``. It intentionally uses only the
standard library.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import os
import selectors
import signal
import subprocess
import sys
import time
from collections.abc import Sequence

_PR_SET_CHILD_SUBREAPER = 36
_CLEANUP_TIMEOUT_SEC = 5.0
_DRAIN_TIMEOUT_SEC = 2.0
_POLL_INTERVAL_SEC = 0.02
_CONTAINMENT_FAILURE = 125
_DIRECT_TIMEOUT = 124
_RESERVED_CHILD_STATUS = 126
_termination_signal: int | None = None


def _request_termination(signum: int, _frame: object) -> None:
    global _termination_signal
    _termination_signal = signum


def _set_child_subreaper() -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def _direct_children() -> list[int]:
    path = f"/proc/self/task/{os.getpid()}/children"
    with open(path, encoding="ascii") as stream:
        value = stream.read().strip()
    if not value:
        return []
    return [int(item) for item in value.split()]


def _reap_children() -> None:
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return


def _signal_pid(pid: int, signum: int) -> None:
    try:
        descriptor = os.pidfd_open(pid)
    except ProcessLookupError:
        return
    try:
        signal.pidfd_send_signal(descriptor, signum)
    except ProcessLookupError:
        pass
    finally:
        os.close(descriptor)


def _preflight_pidfds() -> None:
    descriptor = os.pidfd_open(os.getpid())
    try:
        signal.pidfd_send_signal(descriptor, 0)
    finally:
        os.close(descriptor)


def _kill_process_group(pid: int) -> None:
    for signum in (signal.SIGSTOP, signal.SIGKILL):
        try:
            os.killpg(pid, signum)
        except ProcessLookupError:
            return
        except PermissionError:
            continue


def _kill_adopted_descendants(deadline: float) -> tuple[bool, str]:
    stable_empty_passes = 0
    while time.monotonic() < deadline:
        _reap_children()
        children = _direct_children()
        if not children:
            stable_empty_passes += 1
            if stable_empty_passes >= 2:
                return True, ""
            time.sleep(_POLL_INTERVAL_SEC)
            continue
        stable_empty_passes = 0
        for pid in children:
            _signal_pid(pid, signal.SIGSTOP)
        for pid in children:
            _signal_pid(pid, signal.SIGKILL)
        time.sleep(_POLL_INTERVAL_SEC)
    children = _direct_children()
    return False, f"descendant cleanup timed out; remaining pids: {children}"


def _write_all(descriptor: int, payload: bytes | memoryview) -> None:
    view = memoryview(payload)
    while view:
        try:
            written = os.write(descriptor, view)
        except InterruptedError:
            continue
        if written <= 0:
            raise OSError("short pipe write")
        view = view[written:]


def _close_selector_entry(selector: selectors.BaseSelector, descriptor: int) -> None:
    try:
        selector.unregister(descriptor)
    except KeyError:
        pass
    try:
        os.close(descriptor)
    except OSError:
        pass


def _service_io(
    selector: selectors.BaseSelector,
    prompt: memoryview,
    *,
    timeout: float,
) -> memoryview:
    for key, mask in selector.select(timeout):
        descriptor = key.fd
        kind, target = key.data
        if kind == "stdin" and mask & selectors.EVENT_WRITE:
            try:
                written = os.write(descriptor, prompt[: 64 * 1024])
            except BrokenPipeError:
                written = len(prompt)
            except BlockingIOError:
                continue
            prompt = prompt[written:]
            if not prompt:
                _close_selector_entry(selector, descriptor)
        elif kind in {"stdout", "stderr"} and mask & selectors.EVENT_READ:
            try:
                chunk = os.read(descriptor, 64 * 1024)
            except BlockingIOError:
                continue
            if not chunk:
                _close_selector_entry(selector, descriptor)
            else:
                _write_all(target, chunk)
    return prompt


def _drain_output(
    selector: selectors.BaseSelector,
    prompt: memoryview,
    deadline: float,
) -> tuple[bool, str]:
    for key in list(selector.get_map().values()):
        if key.data[0] == "stdin":
            _close_selector_entry(selector, key.fd)
    while time.monotonic() < deadline:
        output_entries = [
            key for key in selector.get_map().values() if key.data[0] in {"stdout", "stderr"}
        ]
        if not output_entries:
            return True, ""
        prompt = _service_io(
            selector,
            prompt,
            timeout=min(_POLL_INTERVAL_SEC, max(0.0, deadline - time.monotonic())),
        )
    return False, "Codex output pipes did not close after descendant cleanup"


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--timeout-sec", required=True, type=float)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    parsed = parser.parse_args(argv)
    if parsed.command[:1] == ["--"]:
        parsed.command = parsed.command[1:]
    if not parsed.command:
        parser.error("missing Codex command")
    if parsed.timeout_sec <= 0:
        parser.error("--timeout-sec must be positive")
    return parsed


def _exit_code(returncode: int) -> int:
    if returncode < 0:
        return min(255, 128 + abs(returncode))
    return min(255, returncode)


def _register_child_pipes(
    child: subprocess.Popen[bytes],
    selector: selectors.BaseSelector,
) -> None:
    if child.stdin is None or child.stdout is None or child.stderr is None:
        raise RuntimeError("failed to create Codex subprocess pipes")
    descriptors = (
        (child.stdin.fileno(), selectors.EVENT_WRITE, ("stdin", -1)),
        (child.stdout.fileno(), selectors.EVENT_READ, ("stdout", sys.stdout.fileno())),
        (child.stderr.fileno(), selectors.EVENT_READ, ("stderr", sys.stderr.fileno())),
    )
    for descriptor, events, data in descriptors:
        os.set_blocking(descriptor, False)
        selector.register(descriptor, events, data)


def _proxy_child(
    child: subprocess.Popen[bytes],
    selector: selectors.BaseSelector,
    prompt: memoryview,
    timeout_sec: float,
) -> tuple[memoryview, bool, bool]:
    deadline = time.monotonic() + timeout_sec
    while child.poll() is None:
        if _termination_signal is not None:
            return prompt, False, True
        if time.monotonic() >= deadline:
            return prompt, True, False
        prompt = _service_io(
            selector,
            prompt,
            timeout=min(_POLL_INTERVAL_SEC, max(0.0, deadline - time.monotonic())),
        )
    return prompt, False, False


def _stop_child_tree(child: subprocess.Popen[bytes]) -> tuple[int, bool, str]:
    direct_returncode = -signal.SIGKILL
    cleanup_detail = ""
    group_cleanup_ok = True
    try:
        _kill_process_group(child.pid)
    except BaseException as exc:  # noqa: BLE001 - process containment boundary
        group_cleanup_ok = False
        cleanup_detail = f"process-group cleanup failed: {exc}"
    try:
        direct_returncode = child.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            child.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            direct_returncode = child.wait(timeout=1.0)
    try:
        descendants_ok, descendant_detail = _kill_adopted_descendants(
            time.monotonic() + _CLEANUP_TIMEOUT_SEC
        )
    except BaseException as exc:  # noqa: BLE001 - process containment boundary
        return direct_returncode, False, cleanup_detail or f"descendant cleanup failed: {exc}"
    return (
        direct_returncode,
        group_cleanup_ok and descendants_ok,
        cleanup_detail or descendant_detail,
    )


def _drain_and_close_child_pipes(
    child: subprocess.Popen[bytes],
    selector: selectors.BaseSelector | None,
    prompt: memoryview,
) -> tuple[bool, str]:
    drain_ok = False
    drain_detail = ""
    if selector is not None:
        try:
            drain_ok, drain_detail = _drain_output(
                selector,
                prompt,
                time.monotonic() + _DRAIN_TIMEOUT_SEC,
            )
        except BaseException as exc:  # noqa: BLE001 - pipe cleanup boundary
            drain_detail = f"output cleanup failed: {exc}"
        for key in list(selector.get_map().values()):
            _close_selector_entry(selector, key.fd)
        selector.close()
    for stream in (child.stdin, child.stdout, child.stderr):
        if stream is not None:
            with contextlib.suppress(OSError):
                stream.close()
    return drain_ok, drain_detail


def _run(command: Sequence[str], timeout_sec: float) -> int:
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Codex containment requires Linux")
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        raise RuntimeError("Codex containment requires Linux pidfd support")
    _set_child_subreaper()
    _direct_children()
    _preflight_pidfds()

    prompt_bytes = sys.stdin.buffer.read()
    child = subprocess.Popen(
        list(command),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        close_fds=True,
        bufsize=0,
    )
    selector: selectors.BaseSelector | None = None
    prompt = memoryview(prompt_bytes)
    timed_out = False
    interrupted = False
    proxy_error: BaseException | None = None
    try:
        selector = selectors.DefaultSelector()
        _register_child_pipes(child, selector)
        prompt, timed_out, interrupted = _proxy_child(
            child,
            selector,
            prompt,
            timeout_sec,
        )
    except BaseException as exc:  # noqa: BLE001 - child proxy boundary
        proxy_error = exc
    finally:
        direct_returncode, cleanup_ok, cleanup_detail = _stop_child_tree(child)
        drain_ok, drain_detail = _drain_and_close_child_pipes(
            child,
            selector,
            prompt,
        )

    if proxy_error is not None:
        print(f"Codex supervisor proxy failure: {proxy_error}", file=sys.stderr)
        return _CONTAINMENT_FAILURE
    if not cleanup_ok or not drain_ok:
        detail = cleanup_detail or drain_detail
        print(f"Codex supervisor containment failure: {detail}", file=sys.stderr)
        return _CONTAINMENT_FAILURE
    if interrupted:
        signum = _termination_signal or signal.SIGTERM
        return min(255, 128 + signum)
    if timed_out:
        print(f"Codex supervisor exceeded the {timeout_sec:g}s timeout", file=sys.stderr)
        return _DIRECT_TIMEOUT
    exit_code = _exit_code(direct_returncode)
    if exit_code in {_DIRECT_TIMEOUT, _CONTAINMENT_FAILURE}:
        print(f"Codex CLI exited with reserved status {exit_code}", file=sys.stderr)
        return _RESERVED_CHILD_STATUS
    return exit_code


def main(argv: Sequence[str] | None = None) -> int:
    signal.signal(signal.SIGTERM, _request_termination)
    signal.signal(signal.SIGINT, _request_termination)
    parsed = _parse_args(sys.argv[1:] if argv is None else argv)
    try:
        return _run(parsed.command, parsed.timeout_sec)
    except BaseException as exc:  # noqa: BLE001 - executable boundary
        print(f"Codex supervisor initialization failure: {exc}", file=sys.stderr)
        return _CONTAINMENT_FAILURE


if __name__ == "__main__":
    raise SystemExit(main())
