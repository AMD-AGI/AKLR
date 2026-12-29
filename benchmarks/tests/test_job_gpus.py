# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Exercise a shared host using synthetic render nodes and amd-smi JSON."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

# Benchmark modules are imported from benchmarks/, which can also be the name of a third-party package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import job_gpus as gpus


@pytest.mark.parametrize(
    "visible, target, recipe",
    [(8, 8, None), (1, 8, 1), (4, 8, 4), (8, 8, 4), (2, 4, 1)],
)
def test_valid_allocations(visible: int, target: int, recipe: int | None) -> None:
    gpus.validate_gpu_count(visible, target, recipe_gpus=recipe)


@pytest.mark.parametrize(
    "visible, target, recipe",
    [(1, 8, None), (0, 8, 1), (2, 8, 4), (9, 8, 1), (1, 8, 0), (1, 8, True), (1, 0, None)],
)
def test_invalid_allocations(visible: int, target: int, recipe: int | None) -> None:
    with pytest.raises(ValueError, match="visible GPU count"):
        gpus.validate_gpu_count(visible, target, recipe_gpus=recipe)


@pytest.fixture
def host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    drm, pci = tmp_path / "dri", tmp_path / "devices"
    drm.mkdir()
    rows = []
    memory = []
    for index in range(8):
        address = f"0000:{0xA0 + index:02X}:00.0"
        node = f"renderD{128 + index}"
        (pci / address.lower() / "drm" / node).mkdir(parents=True)
        rows.append({"gpu": index, "bdf": address})
        if index == 3:
            (drm / node).touch()
        used = 900 if index == 5 else 1
        usage = {"used_vram": {"value": used}, "total_vram": {"value": 1000}}
        memory.append({"gpu": str(index), "mem_usage": usage})

    def invoke(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert argv[-1] == "--json"
        assert argv[1:-1] in (["list"], ["metric", "--mem-usage"])
        response = rows if argv[1] == "list" else {"gpu_data": memory}
        return subprocess.CompletedProcess(
            argv, 0, stdout="WARNING: driver message\\n" + json.dumps(response)
        )

    monkeypatch.setattr(gpus, "_DEV_DRI", drm)
    monkeypatch.setattr(gpus, "_PCI_DEVICES", pci)
    monkeypatch.setattr(subprocess, "run", invoke)
    return SimpleNamespace(drm=drm, pci=pci, rows=rows, memory=memory)


def test_busy_neighbor_does_not_block_job(host: SimpleNamespace) -> None:
    assert gpus.vram_used_percent() == {3: 0}
    assert gpus.wait_gpus_idle(timeout_s=0) >= 0


def test_full_host_includes_busy_gpu(host: SimpleNamespace) -> None:
    for index in range(8):
        (host.drm / f"renderD{128 + index}").touch()
    assert len(gpus.vram_used_percent()) == 8
    with pytest.raises(gpus.GPUCheckError, match="GPU5 90%"):
        gpus.wait_gpus_idle(timeout_s=0)


def test_unknown_render_node_is_watched(host: SimpleNamespace) -> None:
    host.rows[5]["bdf"] = "0000:ff:00.0"
    assert gpus.vram_used_percent() == {3: 0, 5: 90}


def test_busy_job_waits_for_memory_to_drain(host: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    memory = host.memory[3]["mem_usage"]["used_vram"]
    memory["value"] = 950

    def drain(seconds: float) -> None:
        assert seconds > 0
        memory["value"] = 0

    monkeypatch.setattr(gpus.time, "sleep", drain)
    gpus.wait_gpus_idle()
    assert memory["value"] == 0


def test_no_render_node_is_an_error(host: SimpleNamespace) -> None:
    (host.drm / "renderD131").unlink()
    with pytest.raises(gpus.GPUCheckError, match="No listed GPU"):
        gpus.wait_gpus_idle(timeout_s=0)


@pytest.mark.parametrize("address", ["", "../invalid", "0000:ff:00.9", None])
def test_malformed_pci_address(host: SimpleNamespace, address: str | None) -> None:
    host.rows[3]["bdf"] = address
    with pytest.raises(gpus.GPUCheckError, match="PCI address"):
        gpus.vram_used_percent()


@pytest.mark.parametrize("key", ["rows", "memory"])
def test_duplicate_gpu_index(host: SimpleNamespace, key: str) -> None:
    records = getattr(host, key)
    records.append(records[3])
    with pytest.raises(gpus.GPUCheckError, match="Duplicate"):
        gpus.vram_used_percent()


def test_missing_job_memory_is_an_error(host: SimpleNamespace) -> None:
    host.memory.pop(3)
    with pytest.raises(gpus.GPUCheckError, match="Missing memory"):
        gpus.wait_gpus_idle(timeout_s=0)


@pytest.mark.parametrize("value", ["NaN", -1, 1100, "unavailable"])
def test_invalid_usage_cannot_mean_idle(host: SimpleNamespace, value: str | int) -> None:
    host.memory[3]["mem_usage"]["used_vram"]["value"] = value
    with pytest.raises(gpus.GPUCheckError, match="GPU 3"):
        gpus.vram_used_percent()


def test_incomplete_device_list(host: SimpleNamespace) -> None:
    with pytest.raises(gpus.GPUCheckError, match="2 visible GPUs"):
        gpus.wait_gpus_idle(timeout_s=0, visible=2)


@pytest.mark.parametrize("recipe, expected", [(1, 0), (4, 2), (None, 2)])
def test_command(
    host: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, recipe: int | None, expected: int
) -> None:
    torch = SimpleNamespace(version=SimpleNamespace(hip="mock"), cuda=SimpleNamespace(device_count=lambda: 1))
    monkeypatch.setitem(sys.modules, "torch", torch)
    argv = ["job_gpus.py", "--target-gpus", "8", "--timeout", "0"]
    if recipe is not None:
        argv.extend(["--recipe-gpus", str(recipe)])
    monkeypatch.setattr(sys, "argv", argv)
    if expected:
        with pytest.raises(SystemExit) as error:
            gpus.main()
        assert error.value.code == expected
    else:
        gpus.main()
