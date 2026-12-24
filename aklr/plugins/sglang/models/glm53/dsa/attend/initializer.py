# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, Workload
from aklr.plugins.sglang.models.glm53.dsa.attend.reference import SCALING
from aklr.plugins.sglang.models.glm53.dsa.layout import FP8, FP8_MAX, PAGE, fp8_weight

ENTRIES_AT_ONCE = 2**20  # of the KV cache, drawn at a time
SCORES_AT_ONCE = 2**28  # 1 GB
AGAINST = 0.6  # how much of the second head's o_proj is the first's with the other sign
# The tokens a row attends are the highest in N(0, 1), which neighbouring tokens have in common in part:
RUN, IN_RUN = 16, 0.65  # so many neighbours, so much of the variance


class _AttendInitializer(Initializer):
    """Steps of the workload's traces, which are files beside this one:

        {"description": "...", "slots": 3120768, "steps": [{"rows": 24, "requests": [[6, 70116], [6, 135]]}]}

    slots is the size of the server's KV cache. A request [q, kv] has q rows, the last tokens of its context
    of kv. The rows past the requests' list slot 0 alone: sglang pads a CUDA graph with such rows, and all
    rows of a warm-up are such.

    A request's pages are drawn from the cache, no page twice while there are enough, and never page 0, as in
    sglang's pool. A row lists the whole context if it is no longer than topk.

    Weights are N(0, 1) quantized as the checkpoint's. Every two heads have the same w_vc and attend much the
    same, and o_proj sets them against each other in part. So what is rounded on the way counts for more in
    the output, as in the checkpoint's middle and last layers.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        weights = _weights(sizes, generator)
        groups = []
        for name in workload.traces:
            trace = json.loads((Path(__file__).parent / name).read_text())
            cache = self._cache(trace["slots"], sizes["d_kv"], generator)
            for step in trace["steps"]:
                lists = self._lists(step, trace["slots"], sizes["topk"], generator)
                query = self._queries(lists, cache[:, 0], sizes["heads"], generator)
                groups.append({"query": query, "kv_cache": cache, "topk_indices": lists} | weights)
        return groups

    def _cache(self, slots: int, d_kv: int, generator: torch.Generator) -> torch.Tensor:
        """A KV cache of N(0, 1)."""
        cache = torch.empty(slots, 1, d_kv, dtype=FP8)
        for entries in cache.split(ENTRIES_AT_ONCE):
            entries.copy_(torch.randn(entries.shape, generator=generator))
        return cache

    def _lists(self, step: dict[str, Any], slots: int, topk: int, generator: torch.Generator) -> torch.Tensor:
        """The slots each row attends [rows, topk], then -1."""
        lists = torch.full((step["rows"], topk), -1, dtype=torch.int32)
        pages = torch.randperm(slots // PAGE - 1, generator=generator) + 1
        first = row = 0
        for q, kv in step["requests"]:
            tokens = self._selected(q, kv, topk, generator)
            used = -(-kv // PAGE)
            table = pages[(first + torch.arange(used)) % len(pages)]
            held = table[tokens.clamp(min=0) // PAGE] * PAGE + tokens % PAGE
            lists[row : row + q] = held.where(tokens >= 0, -1).int()
            first += used
            row += q
        lists[row:, 0] = 0
        return lists

    def _selected(self, q: int, kv: int, topk: int, generator: torch.Generator) -> torch.Tensor:
        """The tokens each of a request's rows attends [q, topk], then -1."""
        raise NotImplementedError

    def _queries(
        self, lists: torch.Tensor, cache: torch.Tensor, heads: int, generator: torch.Generator
    ) -> torch.Tensor:
        """The queries [rows, heads, d_kv] of the rows with these lists, for a cache [slots, d_kv]."""
        raise NotImplementedError


class Glm53DsaAttendVerifyInitializer(_AttendInitializer):
    """The rows of a request list most tokens alike, in the order of the context. A query leans to 3 of the
    entries it attends, so that 2 to 10 have most of its softmax, as recorded of GLM-5.3.
    """

    OWN = 0.2  # what decides a row's tokens beside what the request's rows have in common
    FEW = 3  # entries a query leans to, each a tenth less than the one before
    LEAN = (0.18, 0.34)  # to the first of them, drawn between
    SPREAD = 1.1  # of the rest of a query, N(0, 1) times this
    APART = 0.3  # what the second head of two asks beside what the first asks

    def _selected(self, q: int, kv: int, topk: int, generator: torch.Generator) -> torch.Tensor:
        scores = _in_runs(1, kv, generator) + self.OWN * torch.randn(q, kv, generator=generator)
        seen = torch.arange(kv - q + 1, kv + 1)[:, None]
        scores.masked_fill_(torch.arange(kv) >= seen, -torch.inf)
        tokens = scores.topk(min(topk, kv)).indices.sort().values
        tokens = tokens.where(tokens < seen, -1)
        return torch.nn.functional.pad(tokens, (0, topk - tokens.shape[1]), value=-1)

    def _queries(
        self, lists: torch.Tensor, cache: torch.Tensor, heads: int, generator: torch.Generator
    ) -> torch.Tensor:
        entries = _some_entries(lists, cache, heads // 2, self.FEW, generator)
        least, most = self.LEAN
        lean = least + (most - least) * torch.rand(len(lists), heads // 2, 1, generator=generator)
        first = torch.einsum("rpf,rpfd->rpd", lean * (1 - 0.1 * torch.arange(self.FEW)), entries)
        first += self.SPREAD * torch.randn(first.shape, generator=generator)
        second = first + self.APART * torch.randn(first.shape, generator=generator)
        return torch.stack([first, second], 2).flatten(1, 2).to(FP8)


class Glm53DsaAttendPrefillInitializer(_AttendInitializer):
    """Neighbouring rows have most tokens in common, and list them roughly in the order of the context. A
    query's scores are spread as recorded of GLM-5.3's prefills in layers 38 and 74: 4 entries are far above
    the others and have most of its softmax. What two heads write cancels less than in layer 38: there the
    kernels with 64 heads, sglang's too, come out 2 to 3 dB lower than here.
    """

    # what decides a row's tokens: beside what all rows have in common, parts that change from row to row.
    # Each has so much of the variance, and so much in common with the row before's
    CHANGING = ((0.3, 0.975), (0.22, 0.33))
    LATE = 256  # tokens by which a page's may come late in a list
    MEAN, SPREAD = -4, 1.65  # of a query's scores
    FEW, ABOVE = 4, (6, 8)  # entries that score so much above them, drawn between
    ALIKE = 0.3  # how much the rest of two heads' queries is correlated
    LEVEL = 32  # the last values of all queries, and of all entries, are one number: they make the mean

    def _cache(self, slots: int, d_kv: int, generator: torch.Generator) -> torch.Tensor:
        cache = super()._cache(slots, d_kv, generator)
        cache[..., -self.LEVEL :] = -self._level()
        return cache

    def _level(self) -> float:
        return (abs(self.MEAN) / (self.LEVEL * SCALING)) ** 0.5

    def _selected(self, q: int, kv: int, topk: int, generator: torch.Generator) -> torch.Tensor:
        common = _in_runs(1, kv, generator)[0] * (1 - sum(share for share, _ in self.CHANGING)) ** 0.5
        last = [_in_runs(1, kv, generator)[0] for _ in self.CHANGING]
        lists = []
        for seen in torch.arange(kv - q + 1, kv + 1).split(max(1, SCORES_AT_ONCE // kv)):
            scores = common.repeat(len(seen), 1)
            for number, (share, kept) in enumerate(self.CHANGING):
                part = _in_runs(len(seen), kv, generator)
                for row in part:
                    last[number] = row.mul_((1 - kept**2) ** 0.5).add_(last[number], alpha=kept)
                last[number] = last[number].clone()
                scores.add_(part, alpha=share**0.5)
            scores[torch.arange(kv) >= seen[:, None]] = -torch.inf
            highest, tokens = scores.topk(min(topk, kv), dim=1)
            late = torch.rand(len(seen), -(-kv // PAGE), generator=generator) * self.LATE
            places = (tokens + late.gather(1, tokens // PAGE)).where(highest > -torch.inf, torch.inf)
            tokens = tokens.where(highest > -torch.inf, -1).gather(1, places.argsort(dim=1))
            lists.append(torch.nn.functional.pad(tokens, (0, topk - tokens.shape[1]), value=-1))
        return torch.cat(lists)

    def _queries(
        self, lists: torch.Tensor, cache: torch.Tensor, heads: int, generator: torch.Generator
    ) -> torch.Tensor:
        size = (cache.shape[1] - self.LEVEL) * SCALING  # the score of two equal vectors of N(0, 1)
        entries = _some_entries(lists, cache, heads // 2, self.FEW, generator).sum(2)
        least, most = self.ABOVE
        above = least + (most - least) * torch.rand(len(lists), heads // 2, 1, generator=generator)
        first, second = torch.randn(2, *entries.shape, generator=generator)
        second = self.ALIKE * first + (1 - self.ALIKE**2) ** 0.5 * second
        query = torch.stack([first, second], 2) * self.SPREAD * (size * SCALING) ** -0.5
        query += (entries * above / size)[:, :, None]
        query[..., -self.LEVEL :] = self._level()
        return query.flatten(1, 2).to(FP8)


def _in_runs(rows: int, kv: int, generator: torch.Generator) -> torch.Tensor:
    """N(0, 1) [rows, kv], which the tokens of a run have in common in part."""
    runs = torch.randn(rows, -(-kv // RUN), generator=generator).repeat_interleave(RUN, 1)[:, :kv]
    own = torch.randn(rows, kv, generator=generator)
    return own.mul_((1 - IN_RUN) ** 0.5).add_(runs, alpha=IN_RUN**0.5)


def _some_entries(
    lists: torch.Tensor, cache: torch.Tensor, pairs: int, few: int, generator: torch.Generator
) -> torch.Tensor:
    """Some of the entries each row attends, drawn for each two heads [rows, pairs, few, d_kv]."""
    count = (lists >= 0).sum(1)[:, None, None]
    chosen = (torch.rand(len(lists), pairs, few, generator=generator) * count).long()
    return cache[lists.gather(1, chosen.flatten(1)).long()].float().unflatten(1, (pairs, few))


def _weights(sizes: dict[str, int], generator: torch.Generator) -> dict[str, torch.Tensor]:
    heads, latent, d_v, n, k = (sizes[name] for name in ("heads", "latent", "d_v", "n", "k"))
    w_vc = torch.randn(heads // 2, d_v, latent, generator=generator).repeat_interleave(2, 0) * latent**-0.5
    w_scale = w_vc.abs().amax() / FP8_MAX
    first, second = torch.randn(2, n, heads // 2, d_v, generator=generator) * k**-0.5
    second = (1 - AGAINST**2) ** 0.5 * second - AGAINST * first
    o_proj, o_scale = fp8_weight(torch.stack([first, second], 2).flatten(1))
    return {
        "w_vc": (w_vc / w_scale).to(FP8).transpose(1, 2),
        "w_scale": w_scale,
        "o_proj_weight": o_proj,
        "o_proj_weight_scale_inv": o_scale,
    }
