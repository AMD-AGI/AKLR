# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, RangeValue, Workload
from aklr.plugins.sglang.monokernels.glm53.layers.reference import (
    BLOCK,
    FP8,
    FP8_MAX,
    INDEX_PAGE,
    INDEX_TOPK,
    ROUTED,
    SHUFFLED,
    TILE,
    VERIFY_ROWS,
)

# the sizes a workload may leave open: a server's KV cache and rotary tables are as large as it is started
# with. Here they are these, or what the fullest step of the workload's traces needs where that is more.
KV_SLOTS = 65536
N_POSITIONS = 8192
ROPE_BASE = 8000000.0  # GLM-5.3's
EXPERTS_AT_ONCE = 32
# a weight block's scale is that of unit gain times 2 ** u, u uniform over GAIN_SPAN below the weight's most
GAIN_SPAN = 3.0
ATTENTION_MOST = 1.0  # the most of q_b and the absorb weights; the others' is 0
# a row's routed experts' logits are drawn in this span and the others' are 0: no rounding changes a route
ROUTE_LOGITS = (2.5, 4.5)


class Glm53LayerInitializer(Initializer):
    """A group for each step of the workload's traces (_steps), shaped as sglang's tensors are, of any of
    GLM-5.3's three kinds of decoder layer: it makes the inputs the definition lists, each drawn the same way
    whichever the kind.

    A trace is of a model and its traffic, as sparse_mla's are: its first line what the model fixes, then a
    line per step, each request's [q, kv], its rows and the keys its last row sees.

        {"model": "zai-org/GLM-5.3", "topk": 2048}
        [[4, 18]]
        [[4, 3000], [4, 40]]

    The same on every rank, drawn from the seed alone: the stream, the rows' positions, slots, page
    tables and lengths, the KV cache and the index cache (sglang's ranks hold the same entries: qkv_a and
    the indexer are replicated), the rotary tables, the norms, qkv_a, the indexer's weights, the router and
    its bias. Each rank's own: q_b, w_kc, w_vc, o_proj and the experts or the dense MLP, its shard of them.
    The weights are the same in every group.

    Of a layer with experts the stream is normal but for its part in the router's rows' span, which gives
    each row 8 experts of its own draw (ROUTE_LOGITS), routes with a margin no rounding crosses.

    A request's q rows are at positions kv - q .. kv - 1, row t of them seeing kv - q + 1 + t keys, its own
    the last; each is written at its position's slot of the request's page table, whose entries past the
    context are sglang's padding, 0, and no two requests share a page. Of a layer with an indexer a step of
    a multiple of four rows is a verify step, four rows a request: sglang's indexer scores those a request
    at a time. A row of more than 2048 keys has its top-k chosen by score, another's is every key. A layer
    handed its top-k (topk_indices) is handed what an indexer leaves: of a row of more than 2048 keys the
    slots of 2048 of them in any order, of another every key's in order, then -1; its steps are of any
    requests, a draft decode step's a row each.

    Weights are normal at fan_in ** -0.5, in E4M3 at each 128 x 128 block's amax / 448, as a checkpoint's
    are, their scales then drawn apart (GAIN_SPAN), and shuffled as sglang hands them to aiter; a cached KV
    entry is normal, a cached index key normal at its own power-of-two scale, as the layer writes them.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        names = self.definition.inputs
        indexes, has_experts, handed = (
            "index_k_cache" in names,
            "w13_weight" in names,
            "topk_indices" in names,
        )
        steps = _steps(workload, indexes)
        # a page more than the fullest step's: page 0 is sglang's padding
        fullest = 1 + max(sum(-(-kv // INDEX_PAGE) for _, kv in step) for step in steps)
        n = {
            "kv_slots": max(KV_SLOTS, fullest * INDEX_PAGE),
            "n_positions": max(N_POSITIONS, max(kv for step in steps for _, kv in step)),
        }
        n |= {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        # the weights first, then the steps in turn: every tensor is drawn in this order from the two
        # generators, and another order gives a seed other groups
        draws = _Draws(seed)
        weights = _weights(n, draws, indexes, has_experts)
        span = _router_span(weights) if has_experts else None
        # the pages a request's table may hold keys in, of the pages there are: an index page is 64 KV slots
        all_pages = n["index_pages"] if indexes else n["kv_slots"] // INDEX_PAGE
        groups = []
        for step in steps:
            inputs = _step_inputs(step, n, draws.shared, all_pages, indexes, handed, span)
            group = inputs | weights
            groups.append({name: group[name] for name in names})
        return groups


class _Draws:
    """The two generators a rank draws its tensors from, both on its device, and the draws made of them:
    shared is seeded alike on every rank, and so draws the same values on each; own is seeded by the rank.
    """

    def __init__(self, seed: int) -> None:
        self.device = torch.get_default_device()
        rank = torch.distributed.get_rank()
        self.shared = torch.Generator(device=self.device).manual_seed(seed)  # the same on every rank
        self.own = torch.Generator(device=self.device).manual_seed(seed + 1 + rank)

    def normal(self, *shape: int, of: torch.Generator) -> torch.Tensor:
        return torch.randn(*shape, generator=of, device=self.device)

    def norm_weight(self, size: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return (1 + 0.1 * self.normal(size, of=self.shared)).to(dtype)

    def gained(self, scale: torch.Tensor, of: torch.Generator, most: float) -> torch.Tensor:
        log2 = most - GAIN_SPAN * torch.rand(scale.shape, generator=of, device=self.device)
        return scale * torch.pow(2.0, log2)

    def fp8_weights(
        self, count: int, rows: int, cols: int, of: torch.Generator, most: float = 0.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weight, scale = _fp8_blocks(self.normal(count, rows, cols, of=of) * cols**-0.5)
        return weight, self.gained(scale, of, most)

    def fp8_weight(
        self, rows: int, cols: int, of: torch.Generator, most: float = 0.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weight, scale = self.fp8_weights(1, rows, cols, of, most)
        return _marked(weight[0]), scale[0]

    def absorbed(self, heads: int, rows: int, cols: int, kv_lora: int) -> tuple[torch.Tensor, torch.Tensor]:
        """An absorb weight [heads, rows, cols] as sglang holds it, a view of [heads, cols, rows], in E4M3
        at one scale.
        """
        weight = self.normal(heads, cols, rows, of=self.own) * kv_lora**-0.5
        scale = weight.abs().amax() / FP8_MAX
        return (weight / scale).to(FP8).transpose(-1, -2), self.gained(scale, self.own, ATTENTION_MOST)


def _weights(n: dict[str, int], draws: _Draws, indexes: bool, has_experts: bool) -> dict[str, torch.Tensor]:
    """A layer's weights, caches and tables, the same in every group: n are the sizes of the axes."""
    half, d_model = n["d_rope_half"], n["d_model"]
    angles = torch.arange(n["n_positions"])[:, None] * ROPE_BASE ** (-torch.arange(half) / half)
    weights: dict[str, torch.Tensor] = {}
    weights["qkv_a_weight"], weights["qkv_a_scale"] = draws.fp8_weight(n["qkv_a_rows"], d_model, draws.shared)
    if indexes:
        weights["wq_b_weight"], weights["wq_b_scale"] = draws.fp8_weight(
            n["index_q_rows"], n["q_lora"], draws.shared
        )
        weights["wk_weight"], weights["wk_scale"] = draws.fp8_weight(n["d_index"], d_model, draws.shared)
    weights["q_b_weight"], weights["q_b_scale"] = draws.fp8_weight(
        n["q_b_rows"], n["q_lora"], draws.own, ATTENTION_MOST
    )
    weights["o_weight"], weights["o_scale"] = draws.fp8_weight(d_model, n["o_cols"], draws.own)
    weights["w_kc"], weights["w_scale"] = draws.absorbed(n["heads"], n["d_nope"], n["kv_lora"], n["kv_lora"])
    weights["w_vc"], _ = draws.absorbed(n["heads"], n["kv_lora"], n["d_v"], n["kv_lora"])
    if has_experts:
        w13 = [
            draws.fp8_weights(some, n["gate_up_rows"], d_model, draws.own) for some in _counts(n["experts"])
        ]
        w2 = [draws.fp8_weights(some, d_model, n["d_inter"], draws.own) for some in _counts(n["experts"])]
        weights["w13_weight"] = _marked(torch.cat([weight for weight, _ in w13]))
        weights["w13_scale"] = torch.cat([scale for _, scale in w13])
        weights["w2_weight"] = _marked(torch.cat([weight for weight, _ in w2]))
        weights["w2_scale"] = torch.cat([scale for _, scale in w2])
    else:
        weights["gate_up_weight"], weights["gate_up_scale"] = draws.fp8_weight(
            n["gate_up_rows"], d_model, draws.own
        )
        weights["down_weight"], weights["down_scale"] = draws.fp8_weight(d_model, n["d_inter"], draws.own)
    if indexes:
        keys = draws.normal(n["index_pages"] * INDEX_PAGE, n["d_index"], of=draws.shared)
        key_scales = torch.ldexp(
            torch.ones_like(keys[:, 0]), torch.ceil(torch.log2(keys.abs().amax(-1) / FP8_MAX))
        )
        # a page: its keys' values in 16 x 16 tiles [key // 16, value // 16, key % 16, value % 16], then
        # the scales
        tiles = (
            (keys / key_scales[:, None])
            .to(FP8)
            .view(-1, INDEX_PAGE // TILE, TILE, n["d_index"] // TILE, TILE)
        )
        pages = tiles.permute(0, 1, 3, 2, 4).reshape(n["index_pages"], -1).view(torch.uint8)
        weights["index_k_cache"] = torch.cat(
            [pages, key_scales.view(n["index_pages"], INDEX_PAGE).view(torch.uint8)], dim=1
        )
    weights["kv_cache"] = draws.normal(n["kv_slots"], 1, n["d_kv"], of=draws.shared).to(FP8)
    weights["cos_cache"] = angles.cos().to(torch.bfloat16).to(draws.device).view(-1, 1, 1, half)
    weights["sin_cache"] = angles.sin().to(torch.bfloat16).to(draws.device).view(-1, 1, 1, half)
    # sglang's indexer reads the attention's tables, as [positions, 32]
    weights["index_cos"] = weights["cos_cache"].view(-1, half)
    weights["index_sin"] = weights["sin_cache"].view(-1, half)
    weights["input_norm_weight"] = draws.norm_weight(d_model)
    weights["q_a_norm_weight"] = draws.norm_weight(n["q_lora"])
    weights["kv_a_norm_weight"] = draws.norm_weight(n["kv_lora"])
    if indexes:
        weights["weights_proj_weight"] = (draws.normal(n["index_heads"], d_model, of=draws.shared) * 0.02).to(
            torch.bfloat16
        )
        weights["k_norm_weight"] = draws.norm_weight(n["d_index"], torch.float32)
        weights["k_norm_bias"] = 0.1 * draws.normal(n["d_index"], of=draws.shared)
    weights["post_norm_weight"] = draws.norm_weight(d_model)
    if has_experts:
        weights["router_weight"] = (draws.normal(n["routed"], d_model, of=draws.shared) * d_model**-0.5).to(
            torch.bfloat16
        )
        # centred on 0 and narrow beside the scores' spread: it moves most rows' picks, yet keeps the
        # routes spread over the experts
        weights["correction_bias"] = draws.normal(n["routed"], of=draws.shared) * d_model**-0.5
    return weights


def _router_span(weights: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """(router, onto): the router's rows as the stream meets them, past post_norm's weight, and what turns
    logits into the stream that has them.
    """
    router = weights["router_weight"].float() * weights["post_norm_weight"].float()
    return router, torch.linalg.solve(router @ router.T, router)


def _step_inputs(
    step: list[tuple[int, int]],
    n: dict[str, int],
    shared: torch.Generator,
    all_pages: int,
    indexes: bool,
    handed: bool,
    span: tuple[torch.Tensor, torch.Tensor] | None,
) -> dict[str, torch.Tensor]:
    """What a step gives a layer, on shared's device: its rows' stream, positions, slots, and its page
    table, lengths or top-k where the layer takes them. span is _router_span's of a layer with experts.
    """
    d_model, device = n["d_model"], shared.device
    rows = sum(q for q, _ in step)
    used = [-(-kv // INDEX_PAGE) for _, kv in step]  # each request's pages that hold keys
    max_pages = n["max_pages"] if indexes else max(used)
    if max(kv for _, kv in step) > min(n["n_positions"], max_pages * INDEX_PAGE):
        raise ValueError(
            f"{step}: a request of more keys than the {n['n_positions']} positions or the"
            f" {max_pages} pages of a page table"
        )
    if sum(used) > all_pages - 1:
        raise ValueError(f"{step}: {sum(used)} pages, more than the {all_pages - 1} there are")
    pages = 1 + torch.randperm(all_pages - 1, generator=shared, device=device)  # 0 is sglang's padding
    tables = torch.zeros(len(step), max_pages, dtype=torch.int32, device=device)
    first = 0
    for r, count in enumerate(used):
        tables[r, :count] = pages[first : first + count].to(torch.int32)
        first += count
    positions = torch.cat([torch.arange(kv - q, kv, device=device) for q, kv in step])
    of_request = torch.repeat_interleave(
        torch.arange(len(step), device=device), torch.tensor([q for q, _ in step], device=device)
    )
    page_table = tables[of_request]
    slots = page_table[torch.arange(rows, device=device), positions // INDEX_PAGE].long() * INDEX_PAGE
    inputs = {
        "positions": positions,
        "out_cache_loc": slots + positions % INDEX_PAGE,
        "page_table": page_table,
        "seq_lens": (positions + 1).to(torch.int32),
    }
    if handed:
        inputs["topk_indices"] = _handed_on(page_table, positions + 1, shared)
    if span is not None:
        router, onto = span
        experts = torch.stack(
            [torch.randperm(n["routed"], generator=shared, device=device)[:ROUTED] for _ in range(rows)]
        )
        least, most = ROUTE_LOGITS
        drawn = least + (most - least) * torch.rand(rows, ROUTED, generator=shared, device=device)
        logits = torch.zeros(rows, n["routed"], device=device).scatter_(1, experts, drawn)
        stream = torch.randn(rows, d_model, generator=shared, device=device)
        stream = stream - (stream @ router.T - logits) @ onto
    else:
        stream = torch.randn(rows, d_model, generator=shared, device=device)
    inputs["hidden_states"] = stream.to(torch.bfloat16)
    return inputs


def _handed_on(page_table: torch.Tensor, seq_lens: torch.Tensor, draw: torch.Generator) -> torch.Tensor:
    """The top-k an indexer leaves the layers after it, [rows, INDEX_TOPK]: of a row of more keys than
    INDEX_TOPK, the slots of that many of them, drawn, in the order drawn; of another, every key's slot in
    order, then -1.
    """
    top = torch.full((len(page_table), INDEX_TOPK), -1, dtype=torch.int32, device=draw.device)
    for r, keys in enumerate(seq_lens.tolist()):
        if keys > INDEX_TOPK:
            taken = torch.randperm(keys, generator=draw, device=draw.device)[:INDEX_TOPK]
        else:
            taken = torch.arange(keys, device=draw.device)
        top[r, : len(taken)] = page_table[r, taken // INDEX_PAGE] * INDEX_PAGE + (taken % INDEX_PAGE).int()
    return top


def _counts(experts: int) -> list[int]:
    """experts in EXPERTS_AT_ONCE's: an fp32 draft of every expert at once would not fit beside the rest."""
    return [min(EXPERTS_AT_ONCE, experts - at) for at in range(0, experts, EXPERTS_AT_ONCE)]


def _fp8_blocks(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(weights, scales) of fp32 weights [e, n, k]: each in E4M3 at its 128 x 128 block's amax / 448 and
    shuffled in 16 x 16 tiles, as aiter's shuffle_weight leaves it; the blocks' scales [e, n / 128, k / 128],
    the last rows' block the shorter where n is no multiple of 128.
    """
    e, n, k = weight.shape
    padded = torch.zeros(e, -(-n // BLOCK) * BLOCK, k, device=weight.device)
    padded[:, :n] = weight
    scale = padded.view(e, -1, BLOCK, k // BLOCK, BLOCK).abs().amax((2, 4)) / FP8_MAX
    blocks = scale.repeat_interleave(BLOCK, 1)[:, :n].repeat_interleave(BLOCK, 2)
    tiles = (weight / blocks).to(FP8).view(e, n // TILE, TILE, k // (2 * TILE), 2, TILE)
    return tiles.permute(0, 1, 3, 4, 2, 5).contiguous().view(e, n, k), scale


def _marked(weight: torch.Tensor) -> torch.Tensor:
    """A shuffled weight with the mark aiter's shuffle_weight leaves on it, which sglang's calls read."""
    setattr(weight, SHUFFLED, True)
    return weight


def _steps(workload: Workload, indexes: bool) -> list[list[tuple[int, int]]]:
    """The steps the workload is made at, each its requests' (q, kv): every step of its traces, files
    beside this one; indexes tells the layer has an indexer. Raises ValueError where a step is none the
    workload has or none a server runs: its rows outside the workload's, a request of no row or of fewer
    keys than rows, or, of a layer with an indexer, a multiple of four rows that are not four a request.
    """
    if not workload.traces:
        raise NotImplementedError("how many rows a step has and how many keys each sees, is in a trace")
    rows = workload.axes["rows"]
    if isinstance(rows, FixedValue):
        least, most = rows.size, rows.size
    elif isinstance(rows, RangeValue):
        least, most = rows.min, rows.max
    else:
        raise ValueError(f"rows {rows} is neither a size nor a range of sizes")
    steps = []
    for trace in workload.traces:
        lines = (Path(__file__).parent / trace).read_text().splitlines()
        _, *its_steps = (json.loads(line) for line in lines if line.strip())
        for step in its_steps:
            count = sum(q for q, _ in step)
            if not least <= count <= most:
                raise ValueError(f"{trace}: {step}: {count} rows, and the workload's are {least} to {most}")
            if any(q < 1 or kv < q for q, kv in step):
                raise ValueError(f"{trace}: {step}: a request has a row at least, and a key for each")
            if indexes and count % VERIFY_ROWS == 0 and any(q != VERIFY_ROWS for q, _ in step):
                raise ValueError(f"{trace}: {step}: a verify step's requests are of {VERIFY_ROWS} rows")
            steps.append([(q, kv) for q, kv in step])
    return steps
