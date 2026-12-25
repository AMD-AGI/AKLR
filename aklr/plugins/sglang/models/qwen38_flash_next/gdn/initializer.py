# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload
from aklr.plugins.sglang.models.qwen38_flash_next.gdn.reference import FP8_DTYPE, TILE

BF16 = torch.bfloat16
# the checkpoint's own A_log and dt_bias are within these
A_LOG = (-5.5, 3.5)
DT_BIAS = (-9.0, 6.0)
CHUNK = 64  # tokens: sglang takes a snapshot after a multiple of these


class _Qwen38GdnInitializer(Initializer):
    """A layer's weights, the same for every step of a workload, and the steps its traces list: hidden states
    of N(0, 1) and the states a step starts from (_step). A trace is a file beside this one, a list of steps.

    A linear's weight is fp8 codes of N(0, 80), shuffled where sglang shuffles it, with a scale per output
    column that makes its outputs N(0, 1) times 0.5 to 2. The convolution's taps are N(0, 0.5).
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        self.sizes = {
            name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)
        }
        self.generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        held: dict[str, Any] = self._weights() | {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        groups = []
        for trace in workload.traces:
            for step in json.loads((Path(__file__).parent / trace).read_text()):
                made = held | self._step(workload, step)
                groups.append({name: made[name] for name in self.definition.inputs})
        return groups

    def _step(self, workload: Workload, step: dict[str, Any]) -> dict[str, Any]:
        """The inputs of a step of a trace but for what the layer holds."""
        raise NotImplementedError

    def _weights(self) -> dict[str, torch.Tensor]:
        sizes = self.sizes
        hidden, v_heads = sizes["hidden"], sizes["v_heads"]
        weights = {
            "conv_weight": self._normal(sizes["channels"], sizes["taps"], spread=0.5),
            "a_log": self._uniform(v_heads, *A_LOG),
            "dt_bias": self._uniform(v_heads, *DT_BIAS).to(BF16),
            "norm_weight": 1 + self._normal(sizes["value_dim"], spread=0.1),
        }
        for name, rows, cols in (
            ("qkvz", sizes["projected"], hidden),
            ("ba", sizes["gates"], hidden),
            ("out", hidden, sizes["value_width"]),
        ):
            codes = (torch.randn(rows, cols, generator=self.generator) * 80).clamp(-448, 448).to(FP8_DTYPE)
            weights[f"{name}_weight"] = codes if name == "ba" else _shuffled(codes)
            weights[f"{name}_scale"] = torch.exp2(self._uniform(rows, -1, 1))[:, None] / (80 * cols**0.5)
        return weights

    def _states(self, slots: int) -> dict[str, torch.Tensor]:
        """The state pools."""
        v_heads, value_dim, key_dim = (self.sizes[name] for name in ("v_heads", "value_dim", "key_dim"))
        return {
            "conv_state": self._normal(slots, self.sizes["channels"], self.sizes["history"]),
            "delta_state": self._normal(slots, v_heads, value_dim, key_dim, spread=0.1),
        }

    def _normal(self, *shape: int, spread: float = 1.0) -> torch.Tensor:
        return (torch.randn(shape, generator=self.generator) * spread).to(BF16)

    def _uniform(self, count: int, least: float, most: float) -> torch.Tensor:
        return least + (most - least) * torch.rand(count, generator=self.generator)

    def _distinct(self, count: int, below: int) -> torch.Tensor:
        return torch.randperm(below, generator=self.generator)[:count].int()


class Qwen38GdnVerifyInitializer(_Qwen38GdnInitializer):
    """A step is its count of requests, of which the last padding are padding, as a batch filled up to a CUDA
    graph's size has: [{"requests": 5}, {"requests": 10, "padding": 1}, ...]. Every ring begins at a place of
    its own and holds no record, as in a server: sglang 1.0.0 folds all of them into the checkpoints at every
    commit. But the first request's holds "held" of them where the step says so.
    """

    def _step(self, workload: Workload, step: dict[str, Any]) -> dict[str, Any]:
        requests, sizes = step["requests"], self.sizes
        v_heads, value_dim, ring_len = sizes["v_heads"], sizes["value_dim"], sizes["ring_len"]
        rows = requests + 1  # of the rings and of the windows
        ring_d = (rows, v_heads, ring_len, value_dim)
        ring_k = (rows, sizes["k_heads"], ring_len, sizes["key_dim"])
        key_spread = sizes["key_dim"] ** -0.5
        tokens = sizes["window"] - sizes["history"] + 1
        cache_indices = self._distinct(requests, below=requests + 2)
        replay_indices = self._distinct(requests, below=rows)
        write_pos = torch.zeros(rows, dtype=torch.int32)
        write_pos[replay_indices[0]] = step.get("held", 0)
        cache_indices[requests - step.get("padding", 0) :] = -1
        replay_indices[requests - step.get("padding", 0) :] = -1
        return self._states(slots=requests + 2) | {
            "hidden_states": self._normal(requests * tokens, sizes["hidden"]),
            "conv_window": self._normal(rows, sizes["channels"], sizes["window"]),
            "ring_d": self._normal(*ring_d, spread=0.5),
            "ring_d_low": self._normal(*ring_d, spread=0.5 * 2**-10),
            "ring_k": self._normal(*ring_k, spread=key_spread),
            "ring_k_low": self._normal(*ring_k, spread=key_spread * 2**-10),
            "ring_g": -torch.rand(rows, v_heads, ring_len, generator=self.generator),
            "write_pos": write_pos,
            "cache_base": torch.randint(ring_len, (rows,), generator=self.generator, dtype=torch.int32),
            "cache_indices": cache_indices,
            "replay_indices": replay_indices,
            "window_indices": self._distinct(requests, below=rows),
        }


class Qwen38GdnPrefillInitializer(_Qwen38GdnInitializer):
    """A step is the lengths of its sequences and which of them go on from their slots' states:
    [{"lengths": [1000, 24], "prefix": [1, 0]}, ...]. The slot of one that does not holds zeros, as sglang's
    allocator leaves it. In a workload with snapshots each sequence of 64 tokens or more has one, after as
    many whole 64s as it has, as sglang's scheduler sets them.
    """

    def _step(self, workload: Workload, step: dict[str, Any]) -> dict[str, Any]:
        lengths = step["lengths"]
        count = len(lengths)
        has_prefix = torch.tensor(step["prefix"]).bool()
        states = self._states(slots=2 * count + 1)
        slots = self._distinct(2 * count, below=2 * count + 1)
        cache_indices, snapshot_slots = slots.chunk(2)
        for state in states.values():
            state[cache_indices[~has_prefix].long()] = 0
        snapshot_tokens = torch.tensor([length // CHUNK * CHUNK or -1 for length in lengths]).int()
        given = workload.inputs["snapshot_slots"]
        snapshots = isinstance(given, TensorValue) and given.dtype is not None
        return states | {
            "hidden_states": self._normal(sum(lengths), self.sizes["hidden"]),
            "cache_indices": cache_indices,
            "cu_seqlens": torch.tensor([0, *lengths]).cumsum(0).int(),
            "has_prefix": has_prefix,
            "snapshot_slots": snapshot_slots if snapshots else None,
            "snapshot_tokens": snapshot_tokens if snapshots else None,
        }


def _shuffled(weight: torch.Tensor) -> torch.Tensor:
    """A weight [rows, cols] as aiter's shuffle_weight leaves it."""
    rows, cols = weight.shape
    tiles = weight.reshape(rows // TILE, TILE, cols // TILE, TILE).permute(0, 2, 1, 3)
    return tiles.reshape(rows, cols).contiguous()
