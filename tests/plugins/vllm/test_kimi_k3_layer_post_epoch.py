# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""kimi_k3_layer_post across the int32 wrap of its step epoch: the kernel takes the epoch's parity, which picks every
double-buffered half, by & 1 (a negative epoch's signed remainder is -1, half a buffer before the allocation), and the
launch tag from the epoch's low bits by & too, so a tag stays at least 1, never the 0 a cleared mailbox holds."""

import ast
import json
import math
from pathlib import Path

import pytest

_OP = Path(__file__).parents[3] / "aklr/plugins/vllm/models/kimi_k3/layer_post/impls/flydsl"
_SCHEMAS = sorted(_OP.glob("*/*.json"))
_EPOCHS = (0, 1, 2**22 - 1, 2**22, 2**31 - 2, 2**31 - 1, -(2**31), -(2**31) + 1, -(2**22), -2, -1)


def sources(path: Path) -> dict[str, str]:
    return {s["path"]: s["content"] for s in json.loads(path.read_text())["kernel"]["sources"]}


class I32(int):
    """An int32 value whose % is the kernel's signed remainder (C's), not Python's."""

    def __mod__(self, other):
        return I32(int(math.fmod(int(self), int(other))))

    def __and__(self, other):
        return I32(int(self) & int(other))

    def __mul__(self, other):
        return I32(int(self) * int(other))

    def __add__(self, other):
        return I32(int(self) + int(other))


def step_tag_of(path: Path):
    """The committed ``step_tag``, run on host integers."""
    text = sources(path)["kda.py"]
    (node,) = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "step_tag"]
    names = {"uniform": lambda x: x, "ld_i32": lambda epoch, _: I32(epoch), "TAG_SLOTS": 256}
    exec(compile(ast.Module([node], []), "kda.py", "exec"), names)  # noqa: S102
    return names["step_tag"]


def wrapped(epoch: int) -> int:
    return (epoch + 2**31) % 2**32 - 2**31


@pytest.mark.parametrize("path", _SCHEMAS, ids=lambda p: p.parent.name[18:60])
def test_every_committed_kernel_takes_the_epochs_parity_by_and_1(path):
    layer = sources(path)["layer.py"]
    assert "par = uniform(ld_i32(epoch, 0)) & 1\n" in layer
    assert "ld_i32(epoch, 0)) % 2" not in layer


def test_a_launchs_tag_is_at_least_1_at_every_epoch_and_slot():
    step_tag = step_tag_of(_SCHEMAS[0])
    tags = [step_tag(epoch, slot) for epoch in _EPOCHS for slot in range(256)]
    assert min(tags) >= 1 and max(tags) < 2**31


@pytest.mark.parametrize("epoch", _EPOCHS)
def test_the_parity_alternates_from_every_epoch_to_the_next(epoch):
    assert (epoch & 1) != (wrapped(epoch + 1) & 1)


def test_every_committed_kernel_takes_the_same_tag():
    texts = set()
    for path in _SCHEMAS:
        text = sources(path)["kda.py"]
        (node,) = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "step_tag"]
        texts.add(ast.unparse(node))
    assert len(texts) == 1
