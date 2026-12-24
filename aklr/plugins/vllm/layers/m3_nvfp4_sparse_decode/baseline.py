# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vllm runs for the stretch: sparse_attention_nvfp4's own statements, on the branch serving takes."""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["M3Nvfp4SparseDecodeBaseline"]


class M3Nvfp4SparseDecodeBaseline(OpBaseline):
    def baseline(
        self, *, q, kv_cache, topk_idx, block_table, seq_lens, k_scale, v_scale, out_q=None, out_scale=None
    ):
        """vllm's code for the stretch, copied from forward_decode_mxfp8: nothing reimplemented, nothing added. It
        runs there when every call; elsewhere this raises NotImplementedError."""
        import torch

        try:
            from vllm.models.minimax_m3.amd.ops.nvfp4_sparse_decode.host import (
                minimax_m3_nvfp4_sparse_decode_fly,
            )
        except ImportError as e:
            raise NotImplementedError("needs vllm") from e
        if out_q is None:
            out_q = q.new_empty((q.shape[0], q.shape[1] * q.shape[2]), dtype=torch.float8_e4m3fn)
        if out_scale is None:
            out_scale = q.new_empty((q.shape[0], (q.shape[1] * q.shape[2]) // 32), dtype=torch.uint8)
        decode_query_len = 8
        output = None
        place = None
        sm_scale = 0.08838834764831845
        splits = None
        waves_per_eu = None
        xcd_count = None
        minimax_m3_nvfp4_sparse_decode_fly(
            q=q,
            kv_cache=kv_cache,
            topk_idx=topk_idx,
            block_table=block_table,
            seq_lens=seq_lens,
            sm_scale=sm_scale,
            output=output,
            k_scale=k_scale,
            v_scale=v_scale,
            decode_query_len=decode_query_len,
            splits=splits,
            xcd_count=xcd_count,
            out_q=out_q,
            out_scale=out_scale,
            place=place,
            waves_per_eu=waves_per_eu,
        )
        return {"out_q": out_q, "out_scale": out_scale}
