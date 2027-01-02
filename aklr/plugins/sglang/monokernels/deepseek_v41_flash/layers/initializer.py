# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
import math
from pathlib import Path
from typing import Any, NamedTuple

import torch
import torch.distributed as dist
from torch.nn import functional

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.layers.reference import (
    BF16,
    BLOCK_POSITIONS,
    CANDIDATE_BLOCKS,
    EXPERT_WIDTH,
    FP4_MAX,
    FP4_VALUES,
    FP8,
    FP8_MAX,
    INDEX_TOPK,
    RECORD_BYTES,
    ROPE_DIM,
    SCALE_BYTES,
    STREAMS,
)

WINDOW = 128  # tokens of a row's window
PAGE, INDEX_PAGE = 256, 64  # tokens of a page sglang allocates, and entries of one of the index
VALUE_BYTES = RECORD_BYTES - SCALE_BYTES  # of a KV entry
CAPTURED_LAYERS = 3  # whose streams' means sglang keeps side by side
# the sizes of what a workload leaves open: the model's at TP4, and the tables' of a server
SIZES = {
    "mixes": 24,
    "stream_cols": 20480,
    "mix_parts": 3,
    "hidden": 5120,
    "q_lora": 1280,
    "head_dim": 512,
    "q_rows": 8192,
    "all_heads": 64,
    "o_rows": 2048,
    "o_group_cols": 4096,
    "index_q_rows": 4096,
    "index_heads": 32,
    "index_dim": 128,
    "routed": 384,
    "gate_up_rows": 1280,
    "inter_bytes": 320,
    "window_width": WINDOW,
    "window_pages": 175,
    "window_page_bytes": 149760,
}
KV_PAGE_BYTES = {1: 149760, 2: 74880}  # by the tokens of an entry
CONTEXT_PAGES = {1: 16392, 2: 8196}  # of 1048576 tokens and some more

# the root mean square of a norm's weight, about the checkpoint's
NORMS = {"input": 0.03, "q": 0.95, "kv": 0.35, "compress": 0.4, "index_k": 0.5, "post": 0.15}
# the length of a weight's rows over all ranks. About the checkpoint's, but where random weights would leave
# nothing to see: q_b's makes a row attend some tens of its entries, compress_gate's a pair's weights uneven,
# w13's reaches the SwiGLU's limit now and then, o_b's and w2's outputs are half as large as a stream
ROWS = {
    "q_a": 1.5,
    "kv": 1.5,
    "q_b": 5.0,
    "o_a": 1.7,
    "o_b": 5.0,
    "index_q": 2.2,
    "index_head": 3.6,
    "compress": 1.8,
    "compress_gate": 45.0,
    "index_k": 0.6,
    "router": 1 / NORMS["post"],
    "w13": 20.0,
    "w2": 0.067,
}
# a row's routed experts' logits are drawn in this span and the others' are 0, before the attention's output
# is added, whose part in them is about 1: no rounding changes a route
ROUTE_LOGITS = (8.0, 11.0)


class Request(NamedTuple):
    """A request of a step."""

    rows: int
    context: int  # tokens its last row sees; 0: the padding a graph is filled up with
    scored: int | None = None  # of its index keys those that score as they do elsewhere; the others next to 0


class DeepseekV41LayerInitializer(Initializer):
    """A group for each step of the workload's traces, files beside this one: a first line that tells what the
    steps are, then a line a step, a Request each:

        [[6, 40001], [6, 300]]
        [[6, 40001, 300]]

    It makes the inputs the definition lists, whichever the kind of layer. The same on every rank, drawn from
    the seed alone: the stream but for the MoE's output, the step's tables, the caches, the weights that are
    not sharded. Each rank's own: its part of the MoE's output, and its shards. The weights are the same in
    every step; a step's caches are its own, of the pages the fullest step takes.

    What a layer decides is decided by a margin. The streams have a part in the router's rows' span that gives
    each row experts of its own draw (ROUTE_LOGITS). The index keys lie along the direction in which the
    queries of all rows of their request score alike, each at a level that tells who takes it (_key_levels).
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        self.n = SIZES | {
            name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)
        }
        self.is_draft = self.n["window_width"] > WINDOW
        self.given = {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        self.dtypes = {
            name: value.dtype for name, value in workload.inputs.items() if isinstance(value, TensorValue)
        }
        self.shared = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        self.own = torch.Generator(device=torch.get_default_device()).manual_seed(seed + 1 + dist.get_rank())
        steps = _steps(workload)
        # the caches are as large in every step, as a server's: page 0 is padding's, and one is left over
        self.n.setdefault(
            "kv_pages", 2 + max(sum(-(-request.context // PAGE) for request in step) for step in steps)
        )
        weights = self._weights(max(request.context for step in steps for request in step))
        groups = []
        for index, step in enumerate(steps):
            group = weights | self._step(step, index, weights)
            groups.append({name: group[name] for name in self.definition.inputs})
        return groups

    # ---- the weights ----

    def _weights(self, most_tokens: int) -> dict[str, Any]:
        """The layer's weights and scalars, for contexts of at most so many tokens."""
        n, names, shared, own = self.n, self.definition.inputs, self.shared, self.own
        routed, experts, ranks = n["routed"], n["routed"] + 1, dist.get_world_size()
        width, kept = n["gate_up_rows"] // 2, EXPERT_WIDTH // ranks  # sglang pads what a rank keeps
        shard = ranks**-0.5  # of a row's length, where its columns are sharded
        w13, w13_codes = self._fp4_weight("w13", (experts, 2 * width, n["hidden"]), n["hidden"], 1.0)
        w2, w2_codes = self._fp4_weight("w2", (experts, n["hidden"], width), kept, shard)
        for padded in (w13.unflatten(1, (2, width)), w13_codes.unflatten(1, (2, width))):
            padded[:, :, kept:] = 0
        w2[:, :, kept // 2 :] = 0
        w2_codes[:, :, kept // 32 :] = 0
        made: dict[str, Any] = {
            **self._mixer("attn"),
            "input_norm_weight": self._norm("input", n["hidden"]),
            "freqs_cis": _rotary_table(n.get("n_positions", most_tokens), "kv_cache" in names),
            **self._fp8_weight("q_a", n["q_lora"], n["hidden"], shared),
            **self._fp8_weight("kv", n["head_dim"], n["hidden"], shared),
            "q_norm_weight": self._norm("q", n["q_lora"]),
            "kv_norm_weight": self._norm("kv", n["head_dim"]),
            **self._fp8_weight("q_b", n["q_rows"], n["q_lora"], own),
            # up to where attending nothing takes a good part of a head
            "attn_sink": 6 * torch.rand(n["all_heads"], generator=shared),
            "o_a_weight": self._bf16_weight("o_a", n["o_rows"], n["o_group_cols"], own),
            **self._fp8_weight("o_b", n["hidden"], n["o_rows"], own, shard),
            **self._mixer("mlp"),
            "post_norm_weight": self._norm("post", n["hidden"]),
            "router_weight": self._bf16_weight("router", routed, n["hidden"], shared),
            "correction_bias": (10 + 0.1 * torch.randn(routed, generator=shared)).to(
                self.dtypes.get("correction_bias") or BF16
            ),
            "w13_weight": _marked(_gate_up_tiles(w13)),
            "w13_codes": _gate_up_code_tiles(w13_codes),
            "w2_weight": _marked(_down_tiles(w2)),
            "w2_codes": _down_code_tiles(w2_codes),
            "routed_per_row": self.given.get("routed_per_row", 3 if self.is_draft else 6),
            "shuffled": self._is_shuffled(),
        }
        if "index_q_weight" in names:
            made |= {
                **self._fp8_weight("index_q", n["index_q_rows"], n["q_lora"], shared),
                "index_head_weight": self._bf16_weight("index_head", n["index_heads"], n["hidden"], shared),
                "index_head_scale": n["index_dim"] ** -0.5 * n["index_heads"] ** -0.5,
            }
        if "compress_weight" in names:
            projections = [self._bf16_weight("compress", n["head_dim"], n["hidden"], shared)]
            if "pending_pairs" in names:
                projections.append(self._bf16_weight("compress_gate", n["head_dim"], n["hidden"], shared))
            made |= {
                "compress_weight": torch.cat(projections),
                "compress_norm_weight": self._norm("compress", n["head_dim"]),
                "index_k_weight": self._bf16_weight("index_k", n["index_dim"], n["head_dim"], shared),
                "index_k_norm_weight": self._norm("index_k", n["index_dim"]),
            }
        return made

    def _is_shuffled(self) -> bool:
        return self.given.get("shuffled", False)

    def _norm(self, name: str, size: int) -> torch.Tensor:
        return (NORMS[name] * (1 + 0.1 * torch.randn(size, generator=self.shared))).to(BF16)

    def _bf16_weight(self, name: str, rows: int, cols: int, of: torch.Generator) -> torch.Tensor:
        return (torch.randn(rows, cols, generator=of) * ROWS[name] * cols**-0.5).to(BF16)

    def _fp8_weight(
        self, name: str, rows: int, cols: int, of: torch.Generator, shard: float = 1.0
    ) -> dict[str, torch.Tensor]:
        """The weight in fp8 and its codes: a 32 x 32 block's scale is the least power of two holding it."""
        weight = torch.randn(rows, cols, generator=of) * ROWS[name] * shard * cols**-0.5
        blocks = weight.view(rows // 32, 32, cols // 32, 32)
        exponents = _exponents(blocks.abs().amax((1, 3)), FP8_MAX)
        codes = (blocks / torch.exp2(exponents)[:, None, :, None]).to(FP8).view(rows, cols)
        return {
            f"{name}_weight": _tiles(codes) if self._is_shuffled() else codes,
            f"{name}_codes": (exponents + 127).to(torch.uint8),
        }

    def _fp4_weight(
        self, name: str, shape: tuple[int, int, int], kept: int, shard: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bytes [experts, rows, cols / 2] of two codes each and scale codes [experts, rows, cols / 32],
        row by row: any codes, and scales such that the kept of a row's values are as long as ROWS tells,
        times or over 2.
        """
        experts, rows, cols = shape
        packed = torch.randint(0, 256, (experts, rows, cols // 2), dtype=torch.uint8, generator=self.own)
        size = math.sqrt(sum(value**2 for value in FP4_VALUES) / len(FP4_VALUES))
        middle = 127 + round(math.log2(ROWS[name] * shard * kept**-0.5 / size))
        codes = torch.randint(
            middle - 1, middle + 2, (experts, rows, cols // 32), dtype=torch.uint8, generator=self.own
        )
        return packed, codes

    def _mixer(self, name: str) -> dict[str, torch.Tensor]:
        """A hyper-connection as the checkpoint's: its bias takes one stream, and leaves each where it is."""
        n = self.n
        one = torch.randint(STREAMS, (1,), generator=self.shared)
        bias = torch.cat(
            (
                5.5 * functional.one_hot(one, STREAMS).flatten() - 2.8,
                torch.zeros(STREAMS),
                5.6 * torch.eye(STREAMS).flatten() - 2.8,
            )
        )
        return {
            f"{name}_mix_weight": 0.045 * torch.randn(n["mixes"], n["stream_cols"], generator=self.shared),
            f"{name}_mix_scale": torch.tensor([0.1, 0.05, 0.2]),
            f"{name}_mix_bias": bias + 0.3 * torch.randn(n["mixes"], generator=self.shared),
        }

    # ---- a step ----

    def _step(self, step: list[Request], index: int, weights: dict[str, Any]) -> dict[str, Any]:
        """What a step gives the layer, the index'th of the workload."""
        n, names = self.n, self.definition.inputs
        rows_per_request = step[0].rows
        of = torch.arange(len(step)).repeat_interleave(rows_per_request)
        contexts = torch.tensor([request.context for request in step])[of]
        last = torch.arange(1 - rows_per_request, 1).repeat(len(step))
        positions = (contexts - 1 + last).clamp(min=0)
        real = contexts > 0  # not padding
        inputs = self._stream(len(of), weights) | self._window(step, of, positions, real)
        if "captured" in names:
            layers = torch.zeros(len(of), CAPTURED_LAYERS * n["hidden"], dtype=BF16)
            is_read = n.get("captured_rows", index % 2) > 0
            inputs["captured"] = layers[: len(of) * is_read, n["hidden"] : 2 * n["hidden"]]
        if "kv_cache" not in names:
            return inputs
        if "pending_pairs" in names:
            ratio = 2
        elif "index_keys" in names:
            ratio = 1
        elif "kv_page_bytes" in n:
            ratio = KV_PAGE_BYTES[1] // n["kv_page_bytes"]
        else:  # a layer that is handed its selection may be of either
            ratio = 1 + index % 2
        return inputs | self._compressed(step, of, positions, real, ratio, weights | inputs)

    def _stream(self, rows: int, weights: dict[str, Any]) -> dict[str, torch.Tensor]:
        """What the layer before leaves rows, which route as the class tells."""
        n, shared = self.n, self.shared
        router = weights["router_weight"].float() * weights["post_norm_weight"].float()
        onto = torch.linalg.solve(router @ router.T, router)  # turns logits into a stream that has them
        chosen = torch.rand(rows, n["routed"], generator=shared).topk(weights["routed_per_row"]).indices
        least, most = ROUTE_LOGITS
        drawn = least + (most - least) * torch.rand(chosen.shape, generator=shared)
        logits = torch.zeros(rows, n["routed"]).scatter_(1, chosen, drawn)
        noise = torch.randn(rows, STREAMS, n["hidden"], generator=shared)
        residual = noise + (logits[:, None] - noise @ router.T) @ onto
        sizes = torch.exp2(2 * torch.rand(rows, STREAMS, 1, generator=shared) - 1)
        parts = torch.randn(dist.get_world_size(), rows, n["hidden"], generator=shared) * 0.25
        parts = (parts - parts @ router.T @ onto).to(BF16)
        mixes = (
            0.6 * torch.randn(rows, n["mixes"], generator=shared) + self._mixer("before")["before_mix_bias"]
        )
        pre, post, comb = mixes.split((STREAMS, STREAMS, STREAMS**2), dim=1)
        comb = comb.view(rows, STREAMS, STREAMS).softmax(2)
        for _ in range(20):
            comb = comb / comb.sum(2, keepdim=True)
            comb = comb / comb.sum(1, keepdim=True)
        return {
            "mlp_sum": parts.float().sum(0),  # not an input: what _index_queries reads
            "mlp_out": parts[dist.get_rank()].clone(),
            "residual": (residual * sizes).to(BF16),
            "post": 2 * post.sigmoid(),
            "comb": comb,
            "pre": pre.sigmoid(),
        }

    def _window(
        self, step: list[Request], of: torch.Tensor, positions: torch.Tensor, real: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """The rows' places in the window's cache. A window lies on two pages at the most."""
        n, rows_per_request = self.n, step[0].rows
        pages = 1 + torch.randperm(n["window_pages"] - 1, generator=self.shared)[: 2 * len(step)].view(-1, 2)
        first = (positions[::rows_per_request] - WINDOW).clamp(min=0) // PAGE  # of each request

        def slots(at: torch.Tensor) -> torch.Tensor:
            """Of the places at [rows, any] in the rows' contexts; -1 where there is none."""
            page = pages[of[:, None], (at // PAGE - first[of][:, None]).clamp(0, 1)]
            return torch.where(at < 0, -1, page * PAGE + at % PAGE) * real[:, None]

        if self.is_draft:  # the last tokens before the request's block, the oldest first, then the block
            start = positions[::rows_per_request][of]
            context = start.clamp(max=WINDOW)
            lens = context + rows_per_request
            listed = (start - context)[:, None] + torch.arange(n["window_width"])
        else:  # the row's own, then those before it
            lens = (positions + 1).clamp(max=WINDOW)
            listed = positions[:, None] - torch.arange(n["window_width"])
        window_slots = slots(listed)
        window_slots[torch.arange(n["window_width"]) >= lens[:, None]] = -1
        return {
            "positions": positions,
            "window_out_slots": slots(positions[:, None])[:, 0].int(),
            "window_cache": self._kv_cache(n["window_pages"], n["window_page_bytes"], compressed=False),
            "window_slots": window_slots.int(),
            "window_lens": lens.int(),
        }

    def _compressed(
        self,
        step: list[Request],
        of: torch.Tensor,
        positions: torch.Tensor,
        real: torch.Tensor,
        ratio: int,
        c: dict[str, Any],
    ) -> dict[str, Any]:
        """The compressed KV, its index and the tables to them, of entries of ratio tokens; c is what the step
        has beside them.
        """
        n, names, shared, rows_per_request = self.n, self.definition.inputs, self.shared, step[0].rows
        entries = PAGE // ratio  # of a page
        index_pages = entries // INDEX_PAGE
        counts = [-(-request.context // PAGE) for request in step]
        kv_pages = n["kv_pages"]
        drawn = 1 + torch.randperm(kv_pages - 1, generator=shared)  # 0 is padding's
        tables = torch.zeros(
            len(step), n.get("context_pages", CONTEXT_PAGES[ratio]) // index_pages, dtype=torch.int64
        )
        for table, pages in zip(tables, drawn.split([*counts, kv_pages - 1 - sum(counts)]), strict=False):
            table[: len(pages)] = pages
        lens = ((positions + 1) // ratio).clamp(min=1)
        inputs: dict[str, Any] = {
            "kv_cache": self._kv_cache(kv_pages, KV_PAGE_BYTES[ratio], compressed=True).view(FP8),
            "topk_slots": self._selection(tables[of], lens, entries),
            "topk_lens": lens.clamp(max=INDEX_TOPK).int(),
        }
        if "index_keys" not in names:
            return inputs
        keys = torch.randint(
            0, 256, (kv_pages * index_pages, 1, 4, INDEX_PAGE, 16), dtype=torch.uint8, generator=shared
        )
        codes = torch.randint(
            124, 127, (kv_pages * index_pages, 1, 4, INDEX_PAGE), dtype=torch.uint8, generator=shared
        )
        toward = self._index_queries(c)
        candidates = torch.full((len(of), CANDIDATE_BLOCKS), -1, dtype=torch.int64)
        is_filtered = max(request.context for request in step) > CANDIDATE_BLOCKS * BLOCK_POSITIONS
        for request, (_, context, scored) in enumerate(step):
            rows = slice(request * rows_per_request, (request + 1) * rows_per_request)
            total, before = context // ratio, max(context - rows_per_request, 0) // ratio
            blocks = self._candidate_blocks(before, lens[rows], is_filtered)
            candidates[rows, : blocks.shape[1]] = blocks
            written = self._index_keys(toward[rows], self._key_levels(before, total, blocks[0]))
            if scored is not None:
                nothing, tiny = torch.randperm(total, generator=shared)[scored:].chunk(2)
                written[0][nothing] = 0
                written[1][tiny] -= 40
            at = torch.arange(total)
            slots = tables[request, at // entries] * entries + at % entries
            keys[slots // INDEX_PAGE, 0, :, slots % INDEX_PAGE] = written[0]
            codes[slots // INDEX_PAGE, 0, :, slots % INDEX_PAGE] = written[1]
        inputs |= {
            "index_keys": keys.view(torch.float4_e2m1fn_x2),
            "index_key_codes": codes,
            "page_table": (tables[:, :, None] * index_pages + torch.arange(index_pages)).flatten(1)[of].int(),
            "compressed_lens": lens.int(),
            "candidate_blocks": candidates.int(),
        }
        # numbers in the pool; 0 is padding's
        ring_size = self.given.get("ring_size", 8 if rows_per_request > 1 else 2)
        ring_rows = n.get("ring_rows", (len(step) + 2) * ring_size)
        requests = 1 + torch.randperm(ring_rows // ring_size - 1, generator=shared)[of]
        token_slots = (tables[of, positions // PAGE] * PAGE + positions % PAGE) * real
        pairs = 0.05 * torch.randn(ring_rows, 2 * n["head_dim"], generator=shared)
        pairs[:, n["head_dim"] :] *= ROWS["compress_gate"] / ROWS["compress"]
        return inputs | {
            "token_slots": token_slots,
            "index_out_slots": torch.where((positions + 1) % ratio == 0, token_slots // ratio, -1),
            "pending_pairs": pairs,
            "row_requests": requests * real,
            "rows_per_request": rows_per_request,
            "ring_size": ring_size,
        }

    def _kv_cache(self, pages: int, page_bytes: int, *, compressed: bool) -> torch.Tensor:
        """Bytes [pages, page_bytes] of random entries, compressed ones rounded to fp4 first, as sglang's."""
        entries = page_bytes // RECORD_BYTES
        cache = torch.zeros(pages, page_bytes, dtype=torch.uint8)
        if not torch.cuda.is_available():  # compiling ahead, without one, reads no values
            return cache
        for part in cache.split(256):
            values = NORMS["kv"] * torch.randn(len(part) * entries, 512, generator=self.shared)
            if compressed:
                groups = values.unflatten(1, (-1, 16))
                scale = (groups.abs().amax(2, keepdim=True) / FP4_MAX).to(FP8).float()
                values = (_fp4_values(_fp4_codes(groups / scale)) * scale).flatten(1)
            blocks = values[:, :448].unflatten(1, (7, 64))
            exponents = _exponents(blocks.abs().amax(2), FP8_MAX)
            fp8 = (blocks / torch.exp2(exponents)[:, :, None]).to(FP8).view(torch.uint8).flatten(1)
            data = torch.cat((fp8, values[:, 448:].to(BF16).view(torch.uint8)), dim=1)
            part[:, : entries * VALUE_BYTES] = data.view(len(part), -1)
            codes = functional.pad((exponents + 127).to(torch.uint8), (0, 1))
            part[:, entries * VALUE_BYTES : entries * RECORD_BYTES] = codes.view(len(part), -1)
        return cache

    def _selection(self, tables: torch.Tensor, lens: torch.Tensor, entries: int) -> torch.Tensor:
        """The slots a layer that selects leaves: INDEX_TOPK of a row's entries, in any order, or all, then
        -1.
        """
        slots = torch.full((len(lens), INDEX_TOPK), -1, dtype=torch.int32)
        for row, count in enumerate(lens.tolist()):
            taken = torch.randperm(count, generator=self.shared)[:INDEX_TOPK]
            slots[row, : len(taken)] = (tables[row, taken // entries] * entries + taken % entries).int()
        return slots

    # ---- the index ----

    def _index_queries(self, c: dict[str, Any]) -> torch.Tensor:
        """Each row's index heads summed by their weights, [rows, index_dim]: a key's score is its product
        with this, but for roundings.
        """
        n = self.n
        streams = c["post"][..., None] * c["mlp_sum"][:, None] + c["comb"].mT @ c["residual"].float()
        x = _rms_norm((c["pre"][..., None] * streams).sum(1), c["input_norm_weight"])
        q_lora = _rms_norm(x @ self._dequantized("q_a", c).T, c["q_norm_weight"])
        heads = (q_lora @ self._dequantized("index_q", c).T).view(len(x), n["index_heads"], n["index_dim"])
        plain, turned = heads.split((n["index_dim"] - ROPE_DIM, ROPE_DIM), dim=2)
        turned = (
            torch.view_as_complex(turned.unflatten(2, (-1, 2)).contiguous())
            * torch.view_as_complex(c["freqs_cis"][c["positions"]])[:, None]
        )
        heads = torch.cat((plain, torch.view_as_real(turned).flatten(2)), dim=2)
        return ((x @ c["index_head_weight"].float().T)[..., None] * heads).sum(1)

    def _dequantized(self, name: str, c: dict[str, Any]) -> torch.Tensor:
        weight, codes = c[f"{name}_weight"], c[f"{name}_codes"]
        scale = torch.exp2(codes.float() - 127).repeat_interleave(32, 0).repeat_interleave(32, 1)
        return (_rows_of_tiles(weight) if self._is_shuffled() else weight).float() * scale

    def _candidate_blocks(self, before: int, lens: torch.Tensor, is_filtered: bool) -> torch.Tensor:
        """The blocks the candidate source leaves each row of a request, [rows, blocks]: drawn ones that hold
        none of the entries of this step, the same for every row, and among them that of its newest entry.
        Where the row has no more than CANDIDATE_BLOCKS, every one, then -1; where no row of the step has
        more, junk, which sglang does not read.
        """
        last = (lens - 1) // BLOCK_POSITIONS
        if not is_filtered:
            return torch.randint(-1, 2**20, (len(lens), CANDIDATE_BLOCKS), generator=self.shared)
        if before // BLOCK_POSITIONS < CANDIDATE_BLOCKS:
            every = torch.arange(CANDIDATE_BLOCKS).expand(len(lens), -1)
            return torch.where(every <= last[:, None], every, -1)
        drawn = torch.randperm(before // BLOCK_POSITIONS, generator=self.shared)[: CANDIDATE_BLOCKS - 1]
        blocks = torch.cat((drawn.expand(len(lens), -1), last[:, None]), dim=1)
        return blocks[:, torch.randperm(CANDIDATE_BLOCKS, generator=self.shared)]

    def _key_levels(self, before: int, total: int, blocks: torch.Tensor) -> torch.Tensor:
        """The score each entry of a request's context is to have, in units of what a key at random scores,
        for a selection that no rounding changes. before entries are there before the step.

        A layer that writes the index itself finds, among the entries before the step, 511 at 5.5 or more,
        which every row takes. The entries the step writes score as they do, within 4 of 0; a row takes the
        best of those it sees. The next, at -6, is for a row that sees none. The rest are under -8. Of a
        candidate source the best 2048 blocks are to be as clear: so many blocks have a key at -6 that these,
        those of the 511 and a block of this step's entries make 2047, and the next has one at -7.25; the step
        has a second block, or that one is taken.

        A layer that only reads the index finds the entries of the step at 10 or more, 504 before them at 11
        or more, and 8 one apart from 3 to 10, of which a row leaves as many of the least as it sees entries
        of the step: so its selection tells which it saw. All these are in the candidate blocks; 512 as good
        as the best are out of them. The rest are under 2.
        """

        def uniform(least: float, most: float, count: int) -> torch.Tensor:
            return least + (most - least) * torch.rand(count, generator=self.shared)

        order = torch.randperm(before, generator=self.shared)
        if "compress_weight" not in self.definition.inputs:
            is_candidate = torch.ones(before, dtype=torch.bool)
            if before // BLOCK_POSITIONS >= CANDIDATE_BLOCKS:
                is_candidate = torch.isin(torch.arange(before) // BLOCK_POSITIONS, blocks)
            levels = uniform(-3, 2, total)
            levels[before:] = uniform(10, 12, total - before)
            taken = order[is_candidate[order]][:INDEX_TOPK]
            levels[taken] = torch.cat((3.0 + torch.arange(8), uniform(11, 12.5, INDEX_TOPK - 8)))[
                : len(taken)
            ]
            others = order[~is_candidate[order]][:INDEX_TOPK]
            levels[others] = uniform(11, 12.5, len(others))
            return levels
        levels = uniform(-10, -8.5, total)
        taken, rest = order.tensor_split([INDEX_TOPK - 1])
        levels[taken] = uniform(5.5, 8, len(taken))
        whole = before // BLOCK_POSITIONS  # blocks without an entry of the step
        if "pending_pairs" in self.definition.inputs or whole < CANDIDATE_BLOCKS:
            levels[rest[:1]] = -6
            return levels
        has_taken = torch.zeros(whole + 1, dtype=torch.bool)
        has_taken[taken // BLOCK_POSITIONS] = True
        others = torch.randperm(whole, generator=self.shared)
        others = others[~has_taken[others]]
        held = CANDIDATE_BLOCKS - 2 - int(has_taken[:whole].sum())
        places = others * BLOCK_POSITIONS + torch.randint(
            BLOCK_POSITIONS, others.shape, generator=self.shared
        )
        levels[places[:held]] = uniform(-6.5, -5.5, held)
        levels[places[held : held + 1]] = -7.25
        return levels

    def _index_keys(self, queries: torch.Tensor, levels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Index keys, (bytes [entries, 4, 16] of two fp4 values, the first in the low half; scale codes
        [entries, 4]), that every one of the queries scores at about the levels: noise of a written key's size
        across the queries, and as much along them as it takes.
        """
        unit = NORMS["index_k"] * queries.norm(dim=1)
        onto = torch.linalg.solve(queries @ queries.T, queries)
        noise = NORMS["index_k"] * torch.randn(len(levels), queries.shape[1], generator=self.shared)
        keys = noise + (levels[:, None] * unit - noise @ queries.T) @ onto
        groups = keys.unflatten(1, (4, 32))
        exponents = _exponents(groups.abs().amax(2), FP4_MAX)
        codes = _fp4_codes(groups / torch.exp2(exponents)[..., None])
        return codes[..., ::2] | codes[..., 1::2] << 4, (exponents + 127).to(torch.uint8)


def _steps(workload: Workload) -> list[list[Request]]:
    """Every step of the workload's traces, of the workload's rows."""
    if not workload.traces:
        raise NotImplementedError("which rows and contexts a step's requests have, is in a trace")
    rows = workload.axes.get("rows")
    steps = []
    for trace in workload.traces:
        _, *lines = (Path(__file__).parent / trace).read_text().splitlines()
        for line in lines:
            step = [Request(*request) for request in json.loads(line)]
            total = FixedValue(size=sum(request.rows for request in step))
            if rows is not None and not rows.contains(total):
                raise ValueError(f"{trace}: {step}: {total.size} rows, and the workload's are {rows}")
            if len({request.rows for request in step}) > 1 or any(0 < r.context < r.rows for r in step):
                raise ValueError(f"{trace}: {step}: requests of as many rows each, and a token for each")
            steps.append(step)
    return steps


def _rotary_table(positions: int, compressed: bool) -> torch.Tensor:
    """The rotary table of the model's layers, cosines and sines [positions, 32, 2]:
    base 10000, or 160000 stretched 16 times by YaRN for the layers with compressed KV.
    """
    dim, trained = ROPE_DIM, 65536
    base = 160000.0 if compressed else 10000.0
    turns = 1 / base ** (torch.arange(0, dim, 2) / dim)
    if compressed:
        low, high = (
            dim * math.log(trained / (beta * 2 * math.pi)) / (2 * math.log(base)) for beta in (32, 1)
        )
        low, high = max(math.floor(low), 0), min(math.ceil(high), dim - 1)
        kept = 1 - ((torch.arange(dim // 2) - low) / (high - low)).clamp(0, 1)
        turns = turns / 16 * (1 - kept) + turns * kept
    angles = torch.outer(torch.arange(positions), turns)
    return torch.stack((angles.cos(), angles.sin()), dim=-1)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x / x.square().mean(-1, keepdim=True).sqrt() * weight.float()


def _exponents(largest: torch.Tensor, most: float) -> torch.Tensor:
    """The exponent of the least power of two that brings the largest magnitude of a group to most or less."""
    return torch.ceil(torch.log2(largest / most))


def _fp4_codes(x: torch.Tensor) -> torch.Tensor:
    """The nearest fp4 values' codes, uint8."""
    values = torch.tensor(FP4_VALUES)
    return (
        torch.bucketize(x.abs().contiguous(), (values[1:] + values[:-1]) / 2).to(torch.uint8)
        | (x < 0).to(torch.uint8) << 3
    )


def _fp4_values(codes: torch.Tensor) -> torch.Tensor:
    return torch.tensor(FP4_VALUES + tuple(-value for value in FP4_VALUES))[codes.int()]


# ---- aiter's layouts ----


def _tiles(weight: torch.Tensor) -> torch.Tensor:
    """An fp8 weight as aiter's shuffle_weight leaves it, in tiles of 16 x 16."""
    rows, cols = weight.shape
    return weight.view(rows // 16, 16, cols // 16, 16).transpose(1, 2).reshape(rows, cols).contiguous()


def _rows_of_tiles(weight: torch.Tensor) -> torch.Tensor:
    rows, cols = weight.shape
    return weight.view(rows // 16, cols // 16, 16, 16).transpose(1, 2).reshape(rows, cols)


def _gate_up_tiles(packed: torch.Tensor) -> torch.Tensor:
    """fp4 bytes [experts, gate rows then up rows, bytes] as aiter interleaves them: 16 rows of the gate, then
    the same 16 of up, each in tiles of 16 rows by 16 bytes.
    """
    experts, rows, width = packed.shape
    halves = packed.view(experts, 2, rows // 32, 16, width // 16, 16)
    return halves.permute(0, 2, 1, 4, 3, 5).reshape(packed.shape).view(torch.float4_e2m1fn_x2)


def _down_tiles(packed: torch.Tensor) -> torch.Tensor:
    experts, rows, width = packed.shape
    tiles = packed.view(experts, rows // 16, 16, width // 16, 16).transpose(2, 3)
    return tiles.reshape(packed.shape).view(torch.float4_e2m1fn_x2)


def _gate_up_code_tiles(codes: torch.Tensor) -> torch.Tensor:
    """Scale codes [experts, gate rows then up rows, groups] as aiter lays them out for such weights, a row of
    the result for each of theirs: by 16 rows and 8 groups, a place in 4 groups first, then the row, then
    which of the two 4s, then gate or up.
    """
    experts, rows, groups = codes.shape
    tiles = codes.view(experts, 2, rows // 32, 16, groups // 8, 2, 4)
    return tiles.permute(0, 2, 4, 6, 3, 5, 1).reshape(-1, groups).contiguous()


def _down_code_tiles(codes: torch.Tensor) -> torch.Tensor:
    """As _gate_up_code_tiles, pairs of 16 rows where it has gate and up; the groups filled up to a
    multiple of 8 with scales of 1.
    """
    codes = functional.pad(codes, (0, -codes.shape[2] % 8), value=127)
    experts, rows, groups = codes.shape
    tiles = codes.view(experts, rows // 32, 2, 16, groups // 8, 2, 4)
    return tiles.permute(0, 1, 4, 6, 3, 5, 2).reshape(-1, groups).contiguous()


def _marked(weight: torch.Tensor) -> torch.Tensor:
    """A shuffled weight with aiter's mark on it, which sglang's calls read."""
    weight.is_shuffled = True  # type: ignore[attr-defined]  # aiter's mark, not a field of a tensor
    return weight
