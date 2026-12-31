# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Tensor, Workload
from aklr.plugins.sglang.monokernels.kimi_k3.mla.reference import FP8, PADDING_ENTRY

# the KV cache's size where the workload fixes none: a byte's offset in it does not fit 32 bits, past which
# a kernel has to address an entry another way
POOL_MB = 4608
DRAWN_AT_ONCE = 1 << 18  # entries of the KV cache drawn at a time: a whole pool's fp32 draft is GBs
SERVER_AXES = ("slots", "kv")  # the axes a workload leaves open: the KV cache's size and kv_indices' length
NAN_BYTE = 0x7F  # a NaN of fp8


class KimiK3MlaInitializer(Initializer):
    """A group for each step of the workload's traces, shaped as sglang's tensors are and all of one shape,
    as a server's steps are: one KV cache, and kv_indices of one length.

    A trace is of a model's traffic, files beside this one: its first line what it is of, then a line per
    step, each request's [q, kv], its tokens in the step and the KV entries its last token sees, the step's
    own included.

        {"model": "Kimi-K3", "steps": "..."}
        [[8, 1000]]
        [[8, 500000]]

    What sglang adds is here, not in the trace. The KV cache, of POOL_MB or of the workload's slots: its
    entry 0 is sglang's padding entry, NaNs, the worst a padded row's write leaves there, and every other
    holds normal values in fp8, those a step is to write too, so a read of another entry or a write left
    out shows. kv_indices, as long as the longest step's entries or as the workload's kv: the requests'
    entries, one run of the cache's, a request's after another's, then drawn entries to its end, as the
    buffer sglang hands over in a CUDA graph's replay holds earlier steps' past kv_indptr's last. The
    step's tokens' are the last a request lists, entries it already holds, as a DSpark verify step's are.
    Over the groups, counted on from the seed, each of these by a count of its own:

    - every other lists a request's entries in the cache's order, as sglang's allocator hands them out of
      its free list, one entry a page, where no other request ran in between; the rest in a drawn order,
      as the free list's is once requests have come and gone; the two trade places each time n_blocks
      has gone through the bank's rows;
    - of every 5, in 3 the run lies across 4 GiB, or at the end of a cache that ends before, in one it
      ends at the last entry and in one it starts at entry 1;
    - n_blocks, where the workload fixes none, goes through 1 to the bank's rows, as the model's MLA
      layers do.

    A step is one group of a seed: which of these a length meets goes by the seed.

    All is drawn from the seed. The weights and the KV cache are the same in every group, w_kc and w_vc
    views of kv_b_proj as sglang makes them, neither contiguous; the stream, the bank and the requests'
    entries are each group's own.

    Every projection's outputs are about normal, so a query's score of an entry is about 1.7 normal: a few
    entries in a thousand take most of a token's attention, and none takes it all.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        names = self.definition.inputs
        axes = {axis.name for arg in names.values() if isinstance(arg, Tensor) for axis in arg.shape}
        n = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        if axes - n.keys() - set(SERVER_AXES):
            raise NotImplementedError(
                f"a workload that fixes no size of {sorted(axes - n.keys() - set(SERVER_AXES))}"
            )
        steps = _steps(workload, n)
        n = {"slots": POOL_MB * 2**20 // n["d_kv"] + 1, "kv": max(sum(kv for _, kv in s) for s in steps)} | n
        written = workload.inputs.get("n_blocks")
        # the weights first, then the KV cache and the steps in turn: another order gives a seed other groups
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        shared = _weights(n, generator) | {"kv_cache": _pool(n["slots"], n["d_kv"], generator)}
        groups: list[dict[str, Any]] = []
        for number, step in enumerate(steps, seed):
            n_blocks = written.value if isinstance(written, ScalarValue) else 1 + number % n["bank_rows"]
            group = _step_inputs(n, generator, step, number) | shared | {"n_blocks": n_blocks}
            groups.append({name: group[name] for name in names})
        return groups


def _normal(generator: torch.Generator, *shape: int) -> torch.Tensor:
    return torch.randn(*shape, generator=generator, device=generator.device)


def _norm_weight(generator: torch.Generator, size: int) -> torch.Tensor:
    return (1 + 0.1 * _normal(generator, size)).to(torch.bfloat16)


def _weights(n: dict[str, int], generator: torch.Generator) -> dict[str, Any]:
    """A layer's weights, the same in every group: n are the sizes of the axes."""
    d_model, heads, d_nope, d_v = n["d_model"], n["heads"], n["d_nope"], n["d_v"]
    q_rank, kv_rank = n["q_rank"], n["kv_rank"]
    weights: dict[str, Any] = {}
    weights["res_proj_weight"] = (_normal(generator, n["one"], d_model) * d_model**-0.5).to(torch.bfloat16)
    weights["res_norm_weight"] = _norm_weight(generator, d_model)
    weights["in_norm_weight"] = _norm_weight(generator, d_model)
    weights["qkv_a_weight"] = (_normal(generator, n["d_latent"], d_model) * d_model**-0.5).to(torch.bfloat16)
    weights["q_a_norm_weight"] = _norm_weight(generator, q_rank)
    weights["kv_a_norm_weight"] = _norm_weight(generator, kv_rank)
    weights["q_b_weight"] = (_normal(generator, n["d_q"], q_rank) * q_rank**-0.5).to(torch.bfloat16)
    # kv_b_proj's weight, a head's rows of K then of V, and the two views of it that
    # KimiK3LinearForCausalLM.post_load_weights makes: w_kc laid out [head, latent, value], w_vc [head,
    # value, latent]
    kv_b = _normal(generator, heads, d_nope + d_v, kv_rank)
    w_kc, w_vc = kv_b.split([d_nope, d_v], dim=1)
    weights["w_kc"] = (w_kc * d_nope**-0.5).to(torch.bfloat16).transpose(1, 2).contiguous().transpose(1, 2)
    weights["w_vc"] = (w_vc * kv_rank**-0.5).to(torch.bfloat16).contiguous().transpose(1, 2)
    weights["g_weight"] = (_normal(generator, n["d_proj"], d_model) * d_model**-0.5).to(torch.bfloat16)
    return weights


def _pool(entries: int, entry_bytes: int, generator: torch.Generator) -> torch.Tensor:
    """A layer's KV cache of entries, as MLATokenToKVPool holds it: the bytes of fp8, every entry set, the
    padding one to NaNs.
    """
    pool = torch.empty(entries, 1, entry_bytes, dtype=torch.uint8, device=generator.device)
    for first in range(0, entries, DRAWN_AT_ONCE):
        drawn = _normal(generator, min(DRAWN_AT_ONCE, entries - first), 1, entry_bytes)
        pool[first : first + drawn.shape[0]] = drawn.to(torch.bfloat16).to(FP8).view(torch.uint8)
    pool[PADDING_ENTRY] = NAN_BYTE
    return pool


def _step_inputs(
    n: dict[str, int], generator: torch.Generator, step: list[tuple[int, int]], number: int
) -> dict[str, Any]:
    """What a step gives the layer but n_blocks and the KV cache: the stream, the bank, and its requests'
    entries of the cache, as AiterAttnBackend lists them and the batch's out_cache_loc tells where the
    tokens' go, laid out as the group of the number is.
    """
    device = generator.device
    entries, total = n["slots"], sum(kv for _, kv in step)
    if total > min(entries - 1, n["kv"]):
        raise ValueError(
            f"{step}: {total} entries, more than the cache's {entries - 1} or kv_indices' {n['kv']}"
        )
    across = min(max(1, 2**32 // n["d_kv"] - total // 2), entries - total)
    first = (across, entries - total, across, 1, across)[number % 5]
    held = torch.arange(first, first + total, dtype=torch.int32, device=device)
    if (number // n["bank_rows"] + number) % 2:
        held = held[torch.randperm(total, generator=generator, device=device)]
    ends = torch.tensor([kv for _, kv in step], device=device).cumsum(0)
    written = torch.cat([held[end - q : end] for (q, _), end in zip(step, ends.tolist(), strict=True)])
    listed = torch.randint(entries, (n["kv"],), generator=generator, device=device, dtype=torch.int32)
    listed[:total] = held
    return {
        "prefix": _normal(generator, n["rows"], n["d_model"]).to(torch.bfloat16),
        "bank": _normal(generator, n["rows"], n["bank_rows"], n["d_model"]).to(torch.bfloat16),
        "out_cache_loc": written.long(),
        "kv_indptr": torch.cat([ends.new_zeros(1), ends]).to(torch.int32),
        "kv_indices": listed,
    }


def _steps(workload: Workload, n: dict[str, int]) -> list[list[tuple[int, int]]]:
    """The steps the workload is made at, each its requests' (q, kv): every step of its traces, files beside
    this one. Raises ValueError for a step the workload has not or no server runs: its rows not the
    workload's, its requests not of the same count of tokens, or a request of fewer entries than tokens.
    """
    if not workload.traces:
        raise NotImplementedError(
            "how many tokens a request has and how many entries they see, is in a trace"
        )
    steps: list[list[tuple[int, int]]] = []
    for trace in workload.traces:
        lines = (Path(__file__).parent / trace).read_text().splitlines()
        _, *its_steps = (json.loads(line) for line in lines if line.strip())
        steps += [[(int(q), int(kv)) for q, kv in step] for step in its_steps]
    for step in steps:
        tokens = {q for q, _ in step}
        if (
            sum(q for q, _ in step) != n["rows"]
            or len(step) != n["bounds"] - 1
            or len(tokens) != 1
            or min(kv - q for q, kv in step) < 0
        ):
            raise ValueError(f"{step}: not a step of {n['rows']} rows, {n['bounds'] - 1} requests' alike")
    return steps
