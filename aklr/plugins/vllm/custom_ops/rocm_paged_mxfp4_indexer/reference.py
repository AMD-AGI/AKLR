# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Correctness, EqualCriterion, Reference


def _dequant(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """vLLM tests/kernels/attention/test_rocm_paged_mxfp4_indexer.py, _dequant."""
    positive = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=values.device, dtype=torch.float32
    )
    lut = torch.cat((positive, -positive))
    codes = torch.stack((values & 15, values >> 4), -1).long()
    return (
        lut[codes].flatten(-2).unflatten(-1, (-1, 32)) * torch.exp2(scales.float() - 127).unsqueeze(-1)
    ).flatten(-2)


def _scores(call: dict[str, Any]) -> list[torch.Tensor]:
    """Undo the 32-token, 16-byte MFMA shuffle and two scale lanes only for live pages."""
    cache = call["kv_cache"]
    entries = cache.shape[1]
    q = _dequant(call["q_values"], call["q_scale"].view(torch.uint8).view(-1, 32, 4))
    scores = []
    for row, length in enumerate(call["seq_lens"].tolist()):
        if length == 0:
            scores.append(q.new_empty(0))
            continue
        pages = call["block_table"][row, : (length + entries - 1) // entries].long()
        data = cache[pages].flatten(1)
        raw, scales = data.split((entries * 64, entries * 4), 1)
        values = raw.reshape(-1, 4, 32, 16).transpose(1, 2).reshape(-1, 64)
        lanes = scales.reshape(-1, 2, 32, 2).permute(0, 2, 3, 1).reshape(-1, 4)
        keys = _dequant(values[:length], lanes[:length])
        scores.append(((q[row] @ keys.T).relu() * call["weights"][row, :, None]).sum(0))
    return scores


def _maxima(scores: torch.Tensor) -> torch.Tensor:
    if not scores.numel():
        return scores
    blocks = torch.nn.functional.pad(scores, (0, -scores.numel() % 8), value=-torch.inf).view(-1, 8).amax(-1)
    blocks[-1] = torch.inf
    return blocks


def _write(target: torch.Tensor, scores: torch.Tensor) -> None:
    n = min(target.numel(), scores.numel())
    target.fill_(-1)
    target[:n] = scores.topk(n).indices.int()


def _valid(row: torch.Tensor, scores: torch.Tensor) -> bool:
    """Upstream _assert_topk tolerance plus exact padding and mandatory higher scores."""
    selected = row[row >= 0].long()
    count = min(row.numel(), scores.numel())
    if selected.numel() != count or selected.unique().numel() != count or (row < -1).any():
        return False
    if not count:
        return True
    if (selected >= scores.numel()).any():
        return False
    finite = scores[torch.isfinite(scores)]
    tol = 1e-4 * finite.abs().max().item() if finite.numel() else 0.0
    return torch.allclose(
        scores[selected].sort(descending=True).values, scores.topk(count).values, atol=tol, rtol=0
    )


class Mxfp4IndexerReference(Reference):
    """Decode top-k with candidate source semantics from test_decode_layers_match_reference."""

    criteria = {name: {torch.int32: EqualCriterion()} for name in ("topk_indices", "candidate_blocks")}

    def run(
        self,
        q_values: torch.Tensor,
        q_scale: torch.Tensor,
        weights: torch.Tensor,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        topk_indices: torch.Tensor,
        max_model_len: int,
        compress_ratio: int,
        candidate_blocks: torch.Tensor | None = None,
        block_ends: torch.Tensor | None = None,
    ) -> None:
        inputs = {
            "q_values": q_values,
            "q_scale": q_scale,
            "weights": weights,
            "kv_cache": kv_cache,
            "block_table": block_table,
            "seq_lens": seq_lens,
        }
        for row, scores in enumerate(_scores(inputs)):
            _write(topk_indices[row], scores)
            if candidate_blocks is not None:
                _write(candidate_blocks[row], _maxima(scores))

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        failures = {}
        for name in self.criteria:
            got, want = actual[name], expected[name]
            if want is None or got is None:
                if got is not want:
                    failures[name] = "unexpected optional output"
            elif got.shape != want.shape or got.dtype != want.dtype or got.device != want.device:
                failures[name] = "wrong shape, dtype or device"
        for name in ("q_values", "q_scale", "weights", "kv_cache", "block_table", "seq_lens", "block_ends"):
            got, want = actual[name], expected[name]
            if got is None or want is None:
                if got is not want:
                    failures[name] = "unexpected optional input"
            elif got.dtype != want.dtype or got.device != want.device or not torch.equal(got, want):
                failures[name] = "modified read-only input"
        if not failures:
            for row, scores in enumerate(_scores(expected)):
                if not _valid(actual["topk_indices"][row], scores):
                    failures["topk_indices"] = f"invalid top-k at row {row}"
                pool = actual["candidate_blocks"]
                if pool is not None and not _valid(pool[row], _maxima(scores)):
                    failures["candidate_blocks"] = f"invalid candidates at row {row}"
        return Correctness(metrics={}, failures=failures)
