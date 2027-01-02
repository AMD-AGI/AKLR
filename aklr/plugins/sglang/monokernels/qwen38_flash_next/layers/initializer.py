# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, Tensor, TensorValue, Workload
from aklr.plugins.sglang.monokernels.qwen38_flash_next.layers.reference import (
    BLOCK_TOKENS,
    FP4_VALUES,
    FP8,
    FP8_MAX,
    KEPT_WIDTH,
    MX_GROUP,
    ROUTED,
    STREAMS,
    TILE,
    TOP_BLOCKS,
    VERIFY_ROWS,
    context_blocks,
    gdn,
    index_query,
    mixed,
    mxfp4,
    qsa,
    top_blocks,
    written_back,
)

BF16 = torch.bfloat16
PAGE = 64  # tokens of a page of the KV cache
# what a workload leaves open, the sizes a server's memory settings gave its pools and tables. The keys, the
# values and the recurrent states are each past the 4 GB a 32-bit offset reaches
SERVER = {
    "slots": 1536,
    "lines": 33,
    "places": 262528,
    "kv_slots": 5 * 2**20,
    "ring_slots": 8 * 33,
    "context_pages": 4098,
    "table_requests": 33,
    "context": 262215,
    "selected": TOP_BLOCKS * BLOCK_TOKENS + BLOCK_TOKENS - 1,
}
THETA = 1e7  # rope_theta
DRAFTED = 4  # the places sglang keeps past a selection's for the tokens drafted since
AT_ONCE = 2**18  # tokens of the KV cache drawn at a time
# the length of a weight's rows: such that what goes into each part of the layer is as large as in the
# checkpoint's own layers on a text (their fp8 rows are a third of this, and meet inputs that go with them),
# but for the experts', whose output is made as large as the attention's, for an error of theirs to show
ROWS = {
    "down": 5.5,
    "up": 1.8,
    "inject": 2.5,
    "qkvz": 3.0,
    "ba": 5.0,
    "qkv": 3.0,
    "index_qk": 3.0,
    "o": 1.5,
    "gate": 1.0,
    "shared_gate": 0.3,
    "w13": 1.5,
    "w2": 1.0,
}
A_LOG, DT_BIAS = (-3.5, 3.5), (-8.0, 2.5)  # the checkpoint's own are within these, about
PROJECTED = 0.9  # the size of a projected value the convolution keeps
STATE = 0.005  # of a recurrent state's entry: an output head's mean square is then about its norm's eps
KEY, VALUE = 1.4, 0.4  # of a cached key's, normalized, and a value's
# a row's routed experts' logits are drawn in this span and the others' are 0, before the attention's output
# is on the streams and they are mixed, which halves the logits and adds a noise of 0.4 to each: no rounding
# changes a route
ROUTE_LOGITS = (10.0, 12.5)
CLEAR = 1.0  # how far a block's score, which roundings move by 0.1, is from the border of the selection
SEARCH = 640  # steps of _nearest's search


class _LayerInitializer(Initializer):
    """A group for each step of the workload's traces, files beside this one: a first line that tells what
    the steps are, then a line a step, each request's [rows, tokens of the context its last row sees], [rows,
    0] for the padding a graph is filled up with:

        [[4, 30003], [4, 102], [4, 0]]

    The layer's weights, and the pools, are the same in every step of a workload. A weight is random, of rows
    of the length ROWS tells. The streams are normal, each of a scale of its own, but for their part in the
    gate's rows' span, which gives each row 10 experts of its own draw with a margin no rounding crosses
    (ROUTE_LOGITS); then _settled moves them. The pools are of a server's sizes (SERVER), what they hold of
    the sizes the layer leaves there.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        self.n = SERVER | {
            name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)
        }
        self.dtypes = {
            name: value.dtype for name, value in workload.inputs.items() if isinstance(value, TensorValue)
        }
        self.generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        held = self._layer() | self._weights() | self._pools()
        steps: list[dict[str, Any]] = []
        for trace in workload.traces:
            _, *lines = (Path(__file__).parent / trace).read_text().splitlines()
            for line in lines:
                requests = json.loads(line)
                rows = sum(count for count, _ in requests)
                steps.append(
                    held | self._step(requests, len(steps)) | {"hidden_states": self._streams(rows, held)}
                )
        if not torch.cuda.is_available():  # compiling ahead, without one, reads no values
            return [{name: step[name] for name in self.definition.inputs} for step in steps]
        settled = self._settled(steps)
        return [
            {name: (step | {"hidden_states": streams})[name] for name in self.definition.inputs}
            for step, streams in zip(steps, settled, strict=True)
        ]

    def _weights(self) -> dict[str, torch.Tensor]:
        """The attention's weights but for its output projection's."""
        raise NotImplementedError

    def _pools(self) -> dict[str, torch.Tensor]:
        """The states or caches and the tables the steps share."""
        raise NotImplementedError

    def _step(self, requests: list[list[int]], index: int) -> dict[str, torch.Tensor]:
        """What a step tells of its requests, index the step's place among the workload's."""
        raise NotImplementedError

    def _attention(self, c: dict[str, Any], x: torch.Tensor) -> torch.Tensor:
        """The reference's attention of this kind of layer on its mixed input."""
        raise NotImplementedError

    def _layer(self) -> dict[str, torch.Tensor]:
        """The weights every kind of layer has."""
        n, hidden = self.n, self.n["hidden"]
        streams, low = STREAMS * hidden, n["low_rank"]
        made: dict[str, torch.Tensor] = {}
        for block in ("attn", "mlp"):
            made |= {
                f"{block}_norm_weight": self._normal(streams, size=0.5),
                f"{block}_down_weight": self._matrix(low, streams, "down"),
                f"{block}_up_weight": self._matrix(streams, low, "up"),
                f"{block}_inject_weight": self._matrix(STREAMS, streams, "inject"),
            }
        experts, width = n["expert_slots"], n["w13_rows"] // 2
        w13, w13_scale = self._mxfp4(experts, 2 * width, hidden, "w13", hidden)
        w2, w2_scale = self._mxfp4(experts, hidden, width, "w2", KEPT_WIDTH)
        for padded in (w13.unflatten(1, (2, width)), w13_scale.unflatten(1, (2, width))):
            padded[:, :, KEPT_WIDTH:] = 0
        w2[:, :, KEPT_WIDTH // 2 :] = 0
        w2_scale[:, :, KEPT_WIDTH // MX_GROUP :] = 0
        return made | {
            **self._fp8("o", hidden, n["o_cols"]),
            "gate_weight": self._matrix(n["experts"], hidden, "gate"),
            "shared_expert_gate_weight": self._matrix(1, hidden, "shared_gate"),
            "w13_weight": _marked(_shuffled(w13)),
            "w13_scale": _shuffled_scale(w13_scale),
            "w2_weight": _marked(_shuffled(w2)),
            "w2_scale": _shuffled_scale(w2_scale),
        }

    def _streams(self, rows: int, held: dict[str, torch.Tensor]) -> torch.Tensor:
        """The streams of rows, which route as the class tells."""
        gate = held["gate_weight"].float()
        experts, hidden = gate.shape
        onto = torch.linalg.solve(gate @ gate.T, gate)  # turns logits into a row that has them
        chosen = torch.rand(rows, experts, generator=self.generator).topk(ROUTED, dim=-1).indices
        logits = torch.zeros(rows, experts).scatter_(1, chosen, self._uniform(ROUTE_LOGITS, rows, ROUTED))
        noise = torch.randn(rows, STREAMS, hidden, generator=self.generator)
        streams = noise + (logits[:, None] - noise @ gate.T) @ onto
        return (streams * torch.exp2(self._uniform((-1.5, 1.5), rows, STREAMS, 1))).flatten(1).to(BF16)

    def _settled(self, steps: list[dict[str, Any]]) -> tuple[torch.Tensor, ...]:
        """The streams of each step's inputs, moved by the least that puts what the attention's fp8 linears
        and the experts' MXFP4 ones take in in the middle of a step of fp8 and of MXFP4. In a bf16 input one
        value in 60 is half way between two of MXFP4: a rounding in its last bit takes it to the other, and
        one such value moves what the experts add by 20 dB, as every product after it moves a little. Settled
        so, every right layer quantizes to the same codes.
        """
        taken, outputs = [], []
        for c in steps:
            x = _fp8_middle(mixed(c, "attn", c["hidden_states"].float())[0])
            self._clear(c, x)
            # the attention writes its pools, which are the kernel's to write
            outputs.append(self._attention(c | self._pool_copies(c), x))
            taken.append(x)
        layer, output = steps[0], torch.cat(outputs)  # the weights are every step's

        def inputs(streams: torch.Tensor) -> torch.Tensor:
            x, gates = mixed(layer, "attn", streams)
            return torch.stack((x, mixed(layer, "mlp", written_back(streams, gates, output))[0]))

        streams = torch.cat([c["hidden_states"].float() for c in steps])
        middles = torch.stack((torch.cat(taken), _mxfp4_middle(inputs(streams)[1])))
        return _nearest(streams, inputs, middles).to(BF16).split([len(x) for x in taken])

    def _clear(self, c: dict[str, Any], x: torch.Tensor) -> None:
        """Makes c's pools such that every right layer reads the same of them, x the attention's input."""

    def _pool_copies(self, c: dict[str, Any]) -> dict[str, torch.Tensor]:
        written = (
            name for name, arg in self.definition.inputs.items() if isinstance(arg, Tensor) and arg.mutable
        )
        return {name: c[name].clone() for name in written}

    def _normal(self, *shape: int, size: float = 1.0) -> torch.Tensor:
        return (torch.randn(shape, generator=self.generator) * size).to(BF16)

    def _uniform(self, span: tuple[float, float], *shape: int) -> torch.Tensor:
        least, most = span
        return least + (most - least) * torch.rand(shape, generator=self.generator)

    def _distinct(self, count: int, least: int, below: int) -> torch.Tensor:
        return least + torch.randperm(below - least, generator=self.generator)[:count]

    def _matrix(self, rows: int, cols: int, name: str) -> torch.Tensor:
        return self._normal(rows, cols, size=ROWS[name] * cols**-0.5)

    def _fp8(self, name: str, rows: int, cols: int) -> dict[str, torch.Tensor]:
        """An fp8 weight, shuffled where sglang shuffles it, with a scale a row, the row's largest magnitude
        at 448, as Quark quantizes; the rows 0.5 to 2 times as long as ROWS tells.
        """
        weight = torch.randn(rows, cols, generator=self.generator)
        weight *= ROWS[name] * cols**-0.5 * torch.exp2(self._uniform((-1, 1), rows, 1))
        scale = weight.abs().amax(1, keepdim=True) / FP8_MAX
        codes = (weight / scale).to(FP8)
        return {f"{name}_weight": codes if name == "ba" else _shuffled(codes), f"{name}_scale": scale}

    def _mxfp4(
        self, experts: int, rows: int, cols: int, name: str, kept: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bytes [experts, rows, cols / 2] of two codes each and scale bytes [experts, rows, cols / 32], row
        by row: any codes, the scales such that the kept of a row's values are as long as ROWS tells, times or
        over 2.
        """
        packed = torch.randint(
            0, 256, (experts, rows, cols // 2), dtype=torch.uint8, generator=self.generator
        )
        codes = (sum(value**2 for value in FP4_VALUES) / len(FP4_VALUES)) ** 0.5  # their root mean square
        middle = round(math.log2(ROWS[name] * kept**-0.5 / codes))
        spread = torch.randint(-1, 2, (experts, rows, cols // MX_GROUP), generator=self.generator)
        return packed, (127 + middle + spread).to(torch.uint8)


class Qwen38GdnLayerInitializer(_LayerInitializer):
    """As _LayerInitializer, of a GDN layer: how long a context is, is nothing it sees. Each request has a
    slot of the state pools and a line of the windows of its own.
    """

    def _weights(self) -> dict[str, torch.Tensor]:
        n = self.n
        return {
            **self._fp8("qkvz", n["qkvz_rows"], n["hidden"]),
            **self._fp8("ba", n["gates"], n["hidden"]),
            "conv_weight": self._normal(n["channels"], n["taps"], size=0.03),
            "a_log": self._uniform(A_LOG, n["v_heads"]),
            "dt_bias": self._uniform(DT_BIAS, n["v_heads"]).to(BF16),
            "head_norm_weight": 1 + self._normal(n["value_dim"], size=0.1),
        }

    def _pools(self) -> dict[str, torch.Tensor]:
        n, dtype = self.n, self.dtypes["ssm_state"]
        state = (n["v_heads"], n["value_dim"], n["key_dim"])
        return {
            "conv_state": self._normal(n["slots"], n["channels"], n["history"], size=PROJECTED),
            "ssm_state": self._drawn((n["slots"], *state), dtype, STATE),
            "conv_window": self._normal(n["lines"], n["channels"], n["window"], size=PROJECTED),
            "ssm_window": self._drawn((n["lines"], n["tokens"], *state), dtype, STATE),
        }

    def _attention(self, c: dict[str, Any], x: torch.Tensor) -> torch.Tensor:
        return gdn(c, x)

    def _drawn(self, shape: tuple[int, ...], dtype: torch.dtype | None, size: float) -> torch.Tensor:
        return torch.randn(shape, generator=self.generator, dtype=dtype) * size

    def _step(self, requests: list[list[int]], index: int) -> dict[str, torch.Tensor]:
        slots = self._distinct(len(requests), 0, self.n["slots"])
        padding = torch.tensor([context == 0 for _, context in requests])
        return {
            "cache_indices": torch.where(padding, -1, slots).int(),
            "window_indices": self._distinct(len(requests), 0, self.n["lines"]).int(),
        }


class Qwen38QsaLayerInitializer(_LayerInitializer):
    """As _LayerInitializer, of a sparse attention layer. A request's context is on pages of its own of the KV
    cache and of the index, drawn from the whole pools; page 0, request 0 and its places of the ring are
    nobody's, and what padding has. A row's positions are apart on the three axes, as after an image, but
    where a layer is given its selection: the draft model's are the same on each. A server gives those as one
    axis expanded, of stride 0; here they are three, for evaluation writes other values into a captured call.

    The ring has 4 places a request, as sglang 1.0.0 has, in every other step 8, as 1.0.1. A selection given
    is what a draft extend step 1 or 2 tokens before left, 512 of its context's blocks, or all, and its last,
    incomplete one, then the tokens drafted since, the row's own the last, as far as they are among the places
    the layer is given: sglang 1.0.1 packs them so. Empty places are after them.
    """

    pages: torch.Tensor  # of the pools, those no request has yet

    def _weights(self) -> dict[str, torch.Tensor]:
        n = self.n
        made = {
            **self._fp8("qkv", n["qkv_rows"], n["hidden"]),
            "q_norm_weight": 0.4 + self._normal(n["head_dim"], size=0.1),
            "k_norm_weight": 0.4 + self._normal(n["head_dim"], size=0.1),
        }
        if "index_qk_weight" in self.definition.inputs:
            made |= {
                **self._fp8("index_qk", n["index_qk_rows"], n["hidden"]),
                "index_q_norm_weight": self._normal(n["index_dim"], size=0.1),
                "index_k_norm_weight": self._normal(n["index_dim"], size=0.1),
            }
        return made

    def _pools(self) -> dict[str, torch.Tensor]:
        n = self.n
        self.pages = self._distinct(n["kv_slots"] // PAGE - 1, 1, n["kv_slots"] // PAGE)
        angles = torch.arange(n["places"])[:, None] * THETA ** -(
            torch.arange(0, n["rotary"], 2) / n["rotary"]
        )
        made = {"cos_sin_cache": torch.cat((angles.cos(), angles.sin()), dim=1)}
        for name, size in (("key_cache", KEY), ("value_cache", VALUE)):
            shape, dtype = (n["kv_slots"], n["kv_heads"], n["head_dim"]), self.dtypes[name]
            made[name] = torch.empty(shape, dtype=dtype)
            if not torch.cuda.is_available():  # compiling ahead, without one, reads no values
                continue
            for part in made[name].split(AT_ONCE):
                part.copy_(torch.randn(part.shape, generator=self.generator) * size)
        if "index_keys" in self.definition.inputs:
            page_blocks = PAGE // BLOCK_TOKENS
            made |= {
                "index_ring": self._normal(n["ring_slots"], 1, n["index_dim"], size=0.4),
                "index_ring_positions": torch.randint(
                    n["places"], (n["ring_slots"], n["position_axes"]), generator=self.generator
                ),
                "index_keys": self._normal(n["kv_slots"] // PAGE, page_blocks, 1, n["index_dim"]),
            }
        return made

    def _step(self, requests: list[list[int]], index: int) -> dict[str, torch.Tensor]:
        n = self.n
        table = torch.zeros(n["table_requests"], n["context"], dtype=torch.int32)
        lines = self._distinct(len(requests), 1, n["table_requests"]).tolist()
        if sum(-(-context // PAGE) for _, context in requests) > len(self.pages):
            raise ValueError(
                f"{requests}: the workload's steps before took the pages of the pool, no two one"
            )
        of: list[int] = []  # each row's request
        places: list[int] = []  # and its place in the context
        for line, (count, context) in zip(lines, requests, strict=True):
            own, self.pages = self.pages.tensor_split([-(-context // PAGE)])
            table[line, : len(own) * PAGE] = (own[:, None] * PAGE + torch.arange(PAGE)).flatten()
            of += [line if context else 0] * count
            places += range(context - count, context) if context else [0] * count
        row_requests, place = torch.tensor(of), torch.tensor(places)
        slots = table[row_requests, place].long()
        made = {
            "out_cache_loc": slots,
            "req_to_token": table,
            "row_requests": row_requests.int(),
            "sequence_lengths": (place + 1).int(),
        }
        if "token_indices" in self.definition.inputs:
            # the first places of a wider table, as sglang holds them
            wider = [self._selection(max(at - row % 2, 0), at + 1) for row, at in enumerate(places)]
            return made | {
                "positions": place.expand(n["position_axes"], -1).contiguous(),
                "token_indices": torch.stack(wider)[:, : n["selected"]],
            }
        ring = BLOCK_TOKENS * (1 + index % 2)  # places a request
        members = place[:, None] - torch.arange(BLOCK_TOKENS - 1, -1, -1)
        whole = (place + 1) % BLOCK_TOKENS == 0
        # past a context any pages
        page_table = torch.randint(
            n["kv_slots"] // PAGE, (n["table_requests"], n["context_pages"]), generator=self.generator
        ).int()
        for line, (_, context) in zip(lines, requests, strict=True):
            page_table[line, : -(-context // PAGE)] = table[line, :context:PAGE] // PAGE
        # the first rows of a longer buffer, as sglang holds them
        positions = torch.zeros(n["position_axes"], 4 * len(place), dtype=torch.int64)
        positions[:, : len(place)] = (place - torch.tensor([[0], [7], [13]])).clamp(min=0)
        return made | {
            "positions": positions[:, : len(place)],
            "index_ring_slots": row_requests * ring + place % ring,
            "index_group_slots": (row_requests[:, None] * ring + members % ring).int(),
            "index_write_slots": (slots // BLOCK_TOKENS * whole).int(),
            "page_table": page_table[row_requests],
            "block_counts": ((place + 1) // BLOCK_TOKENS).int(),
        }

    def _attention(self, c: dict[str, Any], x: torch.Tensor) -> torch.Tensor:
        return qsa(c, x, top_blocks(c, index_query(c, x)) if "index_keys" in c else None)

    def _clear(self, c: dict[str, Any], x: torch.Tensor) -> None:
        """Moves the index keys of the blocks that score near the least one a row selects, by the least that
        takes them CLEAR of it: the rounding of the queries and of the keys then selects no other block.
        """
        if "index_keys" not in c:
            return
        own = c | self._pool_copies(c)
        query = index_query(own, x)
        keys = own["index_keys"].flatten(0, 2)
        for first in range(0, len(query), VERIFY_ROWS):
            places = context_blocks(c, first + VERIFY_ROWS - 1)
            by = query[first : first + VERIFY_ROWS].flatten(0, 1)
            products = keys[places].float() @ by.T
            wanted = products.unflatten(1, (VERIFY_ROWS, -1)).clone()  # [blocks, rows, heads]
            fixed = torch.isin(places, c["index_write_slots"])  # the key the step itself writes
            for row in range(VERIFY_ROWS):
                count = int(c["block_counts"][first + row])
                if count > TOP_BLOCKS:
                    wanted[:count, row] = _cleared(wanted[:count, row], fixed[:count])
            moves = (wanted.flatten(1) - products) @ torch.linalg.solve(by @ by.T, by)
            moved = (keys[places] + moves).to(BF16)
            c["index_keys"].flatten(0, 2)[places[~fixed]] = moved[~fixed]

    def _selection(self, context: int, now: int) -> torch.Tensor:
        """The tokens a row selected of a context, as sglang expands its blocks, then those drafted since, up
        to now, in the places a selection has left and DRAFTED more; of no context, padding's, token 0 at
        every place, as sglang's table starts out.
        """
        blocks = torch.randperm(context // BLOCK_TOKENS, generator=self.generator)[:TOP_BLOCKS]
        tokens = (blocks[:, None] * BLOCK_TOKENS + torch.arange(BLOCK_TOKENS)).flatten()
        since = torch.arange(context // BLOCK_TOKENS * BLOCK_TOKENS, now)  # the last, incomplete block's too
        selection = torch.full((SERVER["selected"] + DRAFTED,), -1 if context else 0, dtype=torch.int32)
        selection[: len(tokens) + len(since)] = torch.cat((tokens, since)).int()
        return selection


def _cleared(products: torch.Tensor, fixed: torch.Tensor) -> torch.Tensor:
    """The products [blocks, heads] of a row's queries with the keys of its blocks, changed so that no block's
    score, the sum of those over 0, is within CLEAR of the border between those selected and the others: a
    block's products over 0 are scaled, or the first made one where it has none. The fixed blocks' stay, and
    the border is chosen away from theirs.
    """
    scores = products.relu().sum(1)
    order = scores.sort(descending=True, stable=True)
    selected = torch.zeros_like(fixed)
    selected[order.indices[:TOP_BLOCKS]] = True
    border = order.values[TOP_BLOCKS - 1 : TOP_BLOCKS + 1].mean().clamp(min=CLEAR)
    for score, its in zip(scores[fixed], selected[fixed], strict=True):
        border = torch.minimum(border, score - CLEAR) if its else torch.maximum(border, score + CLEAR)
    wanted = torch.where(selected, scores.clamp(min=border + CLEAR), scores.clamp(max=border - CLEAR))
    wanted[fixed] = scores[fixed]
    changed = torch.where(products > 0, products * (wanted / scores).nan_to_num(1.0)[:, None], products)
    without = (scores == 0) & (wanted > 0)
    changed[without, 0] = wanted[without]
    return changed


def _nearest(
    x: torch.Tensor, function: Callable[[torch.Tensor], torch.Tensor], wanted: torch.Tensor
) -> torch.Tensor:
    """An x near the one given of which the function is as wanted, about."""
    x = x.clone().requires_grad_()
    search = torch.optim.LBFGS([x], max_iter=SEARCH, history_size=20, line_search_fn="strong_wolfe")

    def distance() -> torch.Tensor:
        search.zero_grad()
        off = (function(x) - wanted).square().sum()
        off.backward()
        return off

    search.step(distance)
    return x.detach()


def _fp8_middle(x: torch.Tensor) -> torch.Tensor:
    """The values x's rows are taken as in fp8, each at its row's scale."""
    scale = x.abs().amax(-1, keepdim=True) / FP8_MAX
    return (x / scale).to(FP8).float() * scale


def _mxfp4_middle(x: torch.Tensor) -> torch.Tensor:
    """The values about nearest x that are in the middle of a step of MXFP4, and of a step wide enough: one
    value on the other side of its step moves what the experts add by 20 dB. A group of 32 has the scale 2 **
    ceil(log2(its largest / 6)), or here the least one over 0.4 of the row's size if that is more, its largest
    raised to 3.25 of it, for at 3 the scale changes; and 5.5 stands for 6, where it changes too.
    """
    groups = x.unflatten(-1, (-1, MX_GROUP))
    size = groups.abs()
    largest = size.amax(-1, keepdim=True)
    least = 0.4 * x.square().mean(-1, keepdim=True)[..., None].sqrt()
    scale = torch.exp2(torch.ceil(torch.log2(torch.maximum(largest / 6, least))))
    top = size == largest
    codes = mxfp4(torch.where(top, size.clamp(min=3.25 * scale), size).flatten(-2)).view_as(size) / scale
    codes = torch.where(codes == 6, 5.5, torch.where(top & (codes == 3), 3.25, codes))
    return (codes.copysign(groups) * scale).flatten(-2)


def _shuffled(weight: torch.Tensor) -> torch.Tensor:
    """Weights [..., rows, cols] as aiter's shuffle_weight leaves them, in tiles of 16 x 16."""
    rows, cols = weight.shape[-2:]
    tiles = weight.unflatten(-1, (cols // TILE, TILE)).unflatten(-3, (rows // TILE, TILE))
    return tiles.transpose(-3, -2).reshape(weight.shape).contiguous()


def _shuffled_scale(scale: torch.Tensor) -> torch.Tensor:
    """Scale bytes [experts, rows, groups] as aiter's e8m0_shuffle leaves them, the groups rounded up to 8
    with scales of 1.
    """
    scale = torch.nn.functional.pad(scale, (0, -scale.shape[2] % 8), value=127)
    experts, rows, groups = scale.shape
    tiles = scale.reshape(experts * rows // 32, 2, 16, groups // 8, 2, 4).permute(0, 3, 5, 2, 4, 1)
    return tiles.reshape(experts, rows, groups).contiguous()


def _marked(weight: torch.Tensor) -> torch.Tensor:
    """A shuffled weight with aiter's mark on it, which sglang's calls read."""
    weight.is_shuffled = True  # type: ignore[attr-defined]  # aiter's mark, not a field of a tensor
    return weight
