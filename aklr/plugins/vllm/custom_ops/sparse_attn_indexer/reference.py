# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Correctness, EqualCriterion, Reference

TILE = 16
# vLLM v0.35.0 tests/kernels/test_top_k_per_row.py compare_top_k_results: indices outside the reference
# set must have reference logits within this tolerance of the reference-only logits.
TOPK_TIE_TOLERANCE = 1e-5


def unshuffled_keys(values: torch.Tensor, block_size: int, head_dim: int) -> torch.Tensor:
    """FP8 bytes [pages, block_size * head_dim] in 16 x 16 tiles as flat keys [pages, block_size, dim]."""
    tiles = values.reshape(-1, block_size // TILE, head_dim // TILE, TILE, TILE)
    return tiles.transpose(2, 3).reshape(-1, block_size, head_dim)


def paged_logits(
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
) -> list[torch.Tensor]:
    """Each request's fp32 logits over its seq_lens keys, in vLLM's FP8 paged MQA arithmetic."""
    _, block_size, key_bytes = index_k_cache.shape
    head_dim = key_bytes - 4
    value_bytes = block_size * head_dim
    flat_cache = index_k_cache.reshape(index_k_cache.shape[0], -1)
    logits = []
    for row, seq_len in enumerate(seq_lens.tolist()):
        pages = block_table[row, : -(-seq_len // block_size)].long()
        cache = flat_cache[pages]
        values = unshuffled_keys(cache[:, :value_bytes], block_size, head_dim)
        keys = values.reshape(-1, head_dim)[:seq_len].view(q_fp8.dtype).float()
        scales = cache[:, value_bytes:].contiguous().view(torch.float32).reshape(-1)[:seq_len]
        scores = torch.nn.functional.linear(keys, q_fp8[row].float()).relu()
        logits.append((scores * weights[row]).sum(dim=1) * scales)
    return logits


def selected_positions(logits: list[torch.Tensor], topk_indices: torch.Tensor) -> None:
    """Writes each request's top-k positions into its row, after the row was cleared."""
    topk = topk_indices.shape[1]
    for row, row_logits in enumerate(logits):
        if row_logits.numel() <= topk:
            positions = torch.arange(row_logits.numel(), device=row_logits.device)
        else:
            positions = row_logits.topk(topk).indices
        topk_indices[row, : positions.numel()] = positions.to(torch.int32)


def _same_selection(actual: torch.Tensor, expected: torch.Tensor, logits: torch.Tensor) -> bool:
    """vLLM's leading-valid top-k rule and compare_top_k_results, judged with reference logits."""
    valid = min(actual.numel(), logits.numel())
    leading, trailing = actual[:valid].long(), actual[valid:]
    if not bool((trailing == -1).all()):
        return False
    in_range = bool(((leading >= 0) & (leading < logits.numel())).all())
    if not in_range or leading.unique().numel() != valid:
        return False
    expected_leading = expected[:valid].long()
    actual_only = leading[~torch.isin(leading, expected_leading)]
    expected_only = expected_leading[~torch.isin(expected_leading, leading)]
    if actual_only.numel() != expected_only.numel():
        return False
    return torch.allclose(
        logits[actual_only].sort().values,
        logits[expected_only].sort().values,
        rtol=TOPK_TIE_TOLERANCE,
        atol=TOPK_TIE_TOLERANCE,
    )


class SparseAttnIndexerReference(Reference):
    """Pure Torch port of vLLM's FP8 paged MQA logits and decode top-k for the shuffled ROCm cache."""

    # The logits follow fp8_paged_mqa_logits_torch: E4M3 keys and queries in fp32, relu per head, head
    # weights, then the key scale. A row's order is free. A different index is accepted only where vLLM's
    # top-k test accepts a tie, using these reference logits. Padding rows must stay -1.

    criteria = {"topk_indices": {torch.int32: EqualCriterion()}}

    def run(
        self,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        index_k_cache: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        topk_indices: torch.Tensor,
        max_model_len: int,
    ) -> None:
        if int(seq_lens.max()) > max_model_len:
            raise ValueError("a request sees more keys than max_model_len")
        topk_indices.fill_(-1)
        selected_positions(paged_logits(q_fp8, weights, index_k_cache, seq_lens, block_table), topk_indices)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        # The model already populated K. A correct top-k cannot excuse corrupting another decode step.
        failures = {}
        for name in ("q_fp8", "weights", "index_k_cache", "seq_lens", "block_table"):
            got, want = actual[name], expected[name]
            if not isinstance(got, torch.Tensor) or got.dtype != want.dtype or got.device != want.device:
                failures[name] = "wrong shape, dtype or device"
                continue
            # Compare FP8 encodings directly, including bit patterns that represent NaNs.
            if name == "q_fp8":
                got, want = got.view(torch.uint8), want.view(torch.uint8)
            if not torch.equal(got, want):
                failures[name] = "modified read-only input"
        if failures:
            return Correctness(metrics={}, failures=failures)
        actual_topk, expected_topk = actual["topk_indices"], expected["topk_indices"]
        if (
            isinstance(actual_topk, torch.Tensor)
            and actual_topk.shape == expected_topk.shape
            and actual_topk.dtype == expected_topk.dtype
            and actual_topk.device == expected_topk.device
        ):
            logits = paged_logits(
                expected["q_fp8"],
                expected["weights"],
                expected["index_k_cache"],
                expected["seq_lens"],
                expected["block_table"],
            )
            actual_topk = actual_topk.clone()
            for row, row_logits in enumerate(logits):
                if _same_selection(actual_topk[row], expected_topk[row], row_logits):
                    actual_topk[row] = expected_topk[row]
        return super().check(actual | {"topk_indices": actual_topk}, expected)
