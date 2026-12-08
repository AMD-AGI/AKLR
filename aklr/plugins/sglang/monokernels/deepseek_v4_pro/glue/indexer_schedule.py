# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The fp4 indexer's prefill schedule of a served verify step, built once a step with the step's metadata. SGLang
builds it there for an unsplit step only, and takes every step as split when attention context parallelism is on;
a verify step is not split over it (only a CP extend is), so each C4 layer's logits launch built its own schedule
(two kernels a layer). The schedule only splits the logits kernel's work: same logits."""

from __future__ import annotations

from aklr.plugins.sglang.monokernels.deepseek_v4_pro.glue import route, served

SGLANG_READS = {
    "srt/layers/attention/deepseek_v4_backend_hip_radix.py": (
        # the condition this piece relaxes for a verify step, and the build it then runs
        '        if (\n            get_parallel().attn_cp_size != 1\n            or getattr(forward_batch, "tbo_children", None)',
        "    get_parallel,",
        "metadata.fp4_prefill_workspace = prepare_fp4_prefill_workspace(\n            indexer_metadata.page_table,\n"
        "            indexer_metadata.compressed_seq_lens,\n            workspace=metadata.fp4_prefill_workspace,",
        "if self._fp4_c4_rowgroup_rows(metadata, forward_batch) is not None:",
    ),
    # the logits launch reads the workspace off the step's metadata
    "srt/layers/attention/dsv4/indexer.py": ("prefill_workspace=metadata.fp4_prefill_workspace,",),
}


def _refresh(orig, backend, forward_batch, metadata=None):
    orig(backend, forward_batch, metadata)
    from sglang.srt.layers.attention.deepseek_v4_backend_hip_radix import get_parallel

    meta = backend.forward_metadata if metadata is None else metadata
    if (
        get_parallel().attn_cp_size == 1  # SGLang built it already
        or not forward_batch.forward_mode.is_target_verify()
        or getattr(forward_batch, "tbo_children", None)
        or getattr(forward_batch, "tbo_parent_token_range", None) is not None
        or not backend._fp4_workspaces_enabled(meta)
        or backend._fp4_c4_rowgroup_rows(meta, forward_batch) is not None
        or not served(forward_batch)
    ):
        return
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import prepare_fp4_prefill_workspace

    meta.fp4_prefill_workspace = prepare_fp4_prefill_workspace(
        meta.indexer_metadata.page_table,
        meta.indexer_metadata.compressed_seq_lens,
        workspace=meta.fp4_prefill_workspace,
    )


def install() -> None:
    from sglang.srt.layers.attention.deepseek_v4_backend_hip_radix import DeepseekV4HipRadixBackend

    route(DeepseekV4HipRadixBackend, "_refresh_fp4_prefill_workspace", _refresh)
