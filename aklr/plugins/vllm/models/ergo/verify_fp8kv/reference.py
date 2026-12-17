# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's global-layer verify attention over an e4m3 cache from its math, and the check."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["ErgoVerifyFp8kvReference"]

# amd_kernels' tolerances of the same attention (bf16 P for P V, bf16 output): per request
_COS_MIN = 0.99998
_REL_L2_MAX = 4e-3


def _check_attention(output, expected, starts, bound) -> dict[str, str]:
    """Each request's rows (``starts``: its first row, then the next request's) against the
    reference: within ``bound`` elementwise, cosine >= _COS_MIN and relative L2 <= _REL_L2_MAX;
    rows of no request unread."""
    written = expected.isfinite().flatten(1).all(dim=1)
    is_passed, detail = bound.compare(output[written], expected[written])
    if not is_passed:
        return {"output": detail}
    bad = []
    for r, (lo, hi) in enumerate(zip(starts[:-1], starts[1:])):
        want = expected[lo:hi].double().flatten()
        if hi <= lo or not bool(want.isfinite().all()):
            continue
        got = output[lo:hi].double().flatten()
        cos = torch.nn.functional.cosine_similarity(got, want, dim=0).item()
        rel = ((got - want).norm() / want.norm()).item()
        if not (cos >= _COS_MIN and rel <= _REL_L2_MAX):
            bad.append(f"request {r}: cosine {cos:.6f}, relative L2 {rel:.2e}")
    return {"output": f"{len(bad)} requests past the bounds, first {bad[0]}"} if bad else {}


class ErgoVerifyFp8kvReference(OpReference):
    def reference(self, *, q, kv_cache, block_table, seq_lens, query_len, sm_scale, k_scale, v_scale, **_):
        """float64 attention from the exact K / V values (rows of padding requests NaN), rounded
        to bf16."""
        rows, num_heads, head_dim = q.shape
        num_kv_heads, page = kv_cache.shape[1], kv_cache.shape[2]
        group = num_heads // num_kv_heads
        out = torch.full((rows, num_heads, head_dim), float("nan"), dtype=torch.float64, device=q.device)
        for r, seq in enumerate(seq_lens.tolist()):
            if seq < query_len:
                continue
            lo, ctx = r * query_len, seq - query_len
            keys = torch.arange(seq, device=q.device)
            kv = kv_cache[block_table[r][keys // page].long(), :, keys % page]
            k = kv[..., :head_dim].double() * k_scale.double()
            v = kv[..., head_dim:].double() * v_scale.double()
            qr = q[lo : lo + query_len].double().view(query_len, num_kv_heads, group, head_dim)
            s = torch.einsum("tgjd,kgd->tgjk", qr, k) * sm_scale
            pos = ctx + torch.arange(query_len, device=q.device)
            s = s.masked_fill(~(keys[None, :] <= pos[:, None])[:, None, None, :], float("-inf"))
            o = torch.einsum("tgjk,kgd->tgjd", torch.softmax(s, dim=-1), v)
            out[lo : lo + query_len] = o.reshape(query_len, num_heads, head_dim)
        starts = torch.arange(0, rows + 1, query_len, dtype=torch.int32)
        return {"output": out.to(torch.bfloat16), "starts": starts}

    def check(self, outputs, expected, schema):
        """Per request: cosine and relative L2 within amd_kernels' bounds of this attention."""
        bound = schema.tensors()["output"].error_bounds[0][1]
        return _check_attention(outputs["output"], expected["output"], expected["starts"].tolist(), bound)
