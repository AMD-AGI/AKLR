# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The processes a kernel is tested in: one on each of some devices, given calls one after another; and
the devices shared out among kernels.
"""

import os
import socket
import threading
import time

import pytest
import torch
import torch.distributed as dist

from aklr.evaluation.processes import Processes, each_on_a_device
from tests.machine import in_processes, needs_gpu, needs_gpus

CALLS: list[int] = []  # a process's own: the calls it has run


def place(_: None) -> tuple[int, int, int]:
    return dist.get_rank(), dist.get_world_size(), torch.cuda.current_device()


def counted() -> tuple[int, int]:
    CALLS.append(len(CALLS))
    return len(CALLS), torch.cuda.current_device()


def refuses() -> None:
    raise ValueError("not here")


def raises_on_rank_1(_: None) -> None:
    if dist.get_rank() == 1:
        raise ValueError("no")
    time.sleep(60)  # the others wait, as for a rank that never calls


def dies(code: int) -> None:
    os._exit(code)


@needs_gpus(4)
@pytest.mark.parametrize("devices", [[0, 1], [3, 2, 1, 0]])
def test_processes_started_together_are_one_group_ranked_in_the_order_of_the_devices(devices):
    size = len(devices)
    assert in_processes(place, None, devices) == [(rank, size, device) for rank, device in enumerate(devices)]


def test_the_port_a_group_meets_at_is_held_from_the_start_until_closed():
    processes = Processes([], distributed=True)
    port = processes._store.port
    with socket.socket() as other, pytest.raises(OSError, match="in use"):
        other.bind(("127.0.0.1", port))
    processes.close()
    with socket.socket() as other:
        other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        other.bind(("127.0.0.1", port))


@needs_gpu
def test_calls_are_run_one_after_another_in_the_same_process_after_its_start():
    device = torch.cuda.current_device()
    processes = Processes([device], distributed=False, start=counted)
    try:
        assert [processes.call(counted) for _ in range(3)] == [[(2, device)], [(3, device)], [(4, device)]]
    finally:
        processes.close()


@needs_gpu
def test_what_the_start_raises_is_the_outcome_of_the_first_call():
    processes = Processes([torch.cuda.current_device()], distributed=False, start=refuses)
    try:
        failure = processes.call(counted)
    finally:
        processes.close()
    assert isinstance(failure, RuntimeError) and str(failure) == "ValueError: not here"


@needs_gpus(2)
def test_one_rank_raising_fails_them_all_without_waiting_for_the_others():
    start = time.monotonic()
    failure = in_processes(raises_on_rank_1, None, [0, 1])
    assert isinstance(failure, RuntimeError)
    assert str(failure) == "rank 1: ValueError: no"
    assert time.monotonic() - start < 30


@needs_gpu
def test_a_process_that_dies_or_is_not_done_in_time_fails_its_call():
    device = torch.cuda.current_device()
    died = in_processes(dies, 3, [device], distributed=False)
    assert isinstance(died, RuntimeError) and str(died) == f"the process on device {device} died, exit code 3"
    late = in_processes(time.sleep, 60, [device], timeout=5, distributed=False)
    assert (
        isinstance(late, TimeoutError) and str(late) == f"the process on device {device} was not done in 5 s"
    )
    assert in_processes(time.sleep, 0, [device], distributed=False) == [None]  # another goes on


@needs_gpus(2)
def test_ranks_not_done_in_time_are_killed():
    failure = in_processes(time.sleep, 60, [0, 1], timeout=5)
    assert isinstance(failure, TimeoutError)
    assert "ranks [0, 1]" in str(failure)


def test_each_item_has_a_device_no_other_has_meanwhile_and_the_results_are_in_the_items_order():
    busy, lock = set(), threading.Lock()

    def fn(item: int, device: int) -> tuple[int, int]:
        with lock:
            assert device not in busy
            busy.add(device)
        time.sleep(0.02 * (6 - item))  # the first the slowest: done last, given first
        with lock:
            busy.remove(device)
        return item, device

    results = list(each_on_a_device(fn, list(range(6)), [0, 1, 2]))
    assert [item for item, _ in results] == list(range(6))
    assert {device for _, device in results} == {0, 1, 2}
    assert list(each_on_a_device(fn, [], [])) == []


def carries_grad() -> bool:
    weight = torch.nn.Parameter(torch.ones(4))
    weight.data = torch.ones(4) * 2
    return (weight * torch.ones(4)).requires_grad


@needs_gpu
def test_a_call_records_no_autograd_graph_though_a_module_holds_parameters():
    processes = Processes([torch.cuda.current_device()], distributed=False)
    try:
        assert processes.call(carries_grad) == [False]
    finally:
        processes.close()
