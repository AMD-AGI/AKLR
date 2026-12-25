# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.dsa_dcp_select_compact.contract import DSA_DCP_SELECT_COMPACT

__all__ = ["dsa_dcp_select_compact"]


@api(DSA_DCP_SELECT_COMPACT)
def dsa_dcp_select_compact(
    scores,
    positions,
    global_lens,
    page_table,
    page_size=64,
    rank=0,
    local_slots=None,
    counts=None,
): ...


@sglang_route(
    "sglang.srt.layers.attention.dsa.dsa_dcp_sharded_hip.DcpTopKHip.__call__",
    versions=("1.0.0",),
)
def _dcp_topk_hip_call(self, logits, local_lens, global_lens, page_table, slots, out_len):
    """sglang's DCP top-k on gfx950 (DcpTopKHip): the local candidate select and the aiter all-gather
    stay sglang's, then dcp_global_slots_kernel<8> and dcp_localize_compact run as one op."""
    import importlib

    import torch

    rows, topk = slots.shape
    page_size = self.page_size
    if (
        topk != 2048
        or page_size != 64
        or rows == 0
        or not slots.is_contiguous()
        or _check_layout(logits, local_lens, global_lens, page_table, slots, out_len)
    ):
        return FallbackReason.OUT_OF_CONTRACT
    parallel = importlib.import_module("sglang.srt.runtime_context").get_parallel()
    world = parallel.attn_dcp_size
    if world not in (2, 4, 8):
        return FallbackReason.OUT_OF_CONTRACT
    dsa_dcp_sharded_hip = importlib.import_module("sglang.srt.layers.attention.dsa.dsa_dcp_sharded_hip")
    rank = parallel.attn_dcp_rank
    if not _supports_dcp_topk_hip(topk, world):
        return FallbackReason.OUT_OF_CONTRACT
    local = torch.empty_like(slots)
    # asked before any work: a fallback after the all-gather would have SGLang's call run it a second time. The
    # dispatcher reads shapes, and that no output shares memory with an input or another output: the stand-ins for
    # what the all-gather and the local select will make are tensors of their own.
    reason = dsa_dcp_select_compact.fallback_reason(
        scores=logits.new_empty((world, rows, topk)),
        positions=logits.new_empty((rows, topk), dtype=torch.int32),
        global_lens=global_lens,
        page_table=page_table,
        page_size=page_size,
        rank=rank,
        local_slots=local,
        counts=out_len,
    )
    if reason is not None:
        return reason
    scores, positions = dsa_dcp_sharded_hip.dcp_local_candidates_hip(
        logits, local_lens, world=world, rank=rank
    )
    gathered = parallel.dcp_group.all_gather(scores, dim=0).view(world, rows, topk)
    result = dsa_dcp_select_compact(
        scores=gathered,
        positions=positions,
        global_lens=global_lens,
        page_table=page_table,
        page_size=page_size,
        rank=rank,
        local_slots=local,
        counts=out_len,
    )
    if isinstance(result, FallbackReason):
        return result
    return local


def _check_layout(logits, local_lens, global_lens, page_table, slots, out_len) -> bool:
    """True where the call is not the plain gfx950 DCP top-k one (row-major dense tensors of this shape)."""
    import torch

    return not (
        all(
            isinstance(t, torch.Tensor) and t.is_cuda and t.is_contiguous()
            for t in (logits, local_lens, global_lens, page_table, slots, out_len)
        )
        and logits.dtype == torch.float32
        and local_lens.dtype == torch.int32
        and global_lens.dtype == torch.int32
        and page_table.dtype == torch.int32
        and slots.dtype == torch.int32
        and out_len.dtype == torch.int32
        and local_lens.shape == (slots.shape[0],)
        and global_lens.shape == (slots.shape[0],)
        and out_len.shape == (slots.shape[0],)
        and page_table.shape[0] == slots.shape[0]
        and logits.shape[0] >= slots.shape[0]
        and page_table.dim() == 2
        and logits.dim() == 2
    )


def _supports_dcp_topk_hip(topk: int, world: int) -> bool:
    import importlib

    return importlib.import_module("sglang.kernels.ops.attention.dsa.dcp_topk_hip").supports_dcp_topk_hip(
        topk, world
    )


# the exchange's ``empty`` by device: the launch's MAX_ROWS words of zeros, built at the model's load, read-only after
_EMPTY_ROWS: dict = {}


def _build_empty_rows() -> None:
    """Fill this process's device's ``empty`` buffer and wait for the fill, before any step: a fill left to a step
    would be asynchronous, so a call on another stream, or inside a graph capture, could read it unfilled."""
    import torch

    on_gpu = torch.cuda.is_available()
    device = torch.device("cuda", torch.cuda.current_device()) if on_gpu else torch.device("cpu")
    if device not in _EMPTY_ROWS:
        buf = torch.zeros(128, dtype=torch.bool, device=device)
        if on_gpu:
            torch.cuda.synchronize(device)
        _EMPTY_ROWS[device] = buf


@sglang_route(
    "sglang.srt.model_executor.model_runner.ModelRunner.load_model", versions=("1.0.0",), around=True
)
def _build_empty_rows_at_load(orig, self):
    result = orig(self)
    _build_empty_rows()
    return result


@sglang_route(
    "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm.dcp_a2a_lse_reduce",
    versions=("1.0.0",),
)
def _dcp_a2a_lse_reduce(
    cp_attn_out,
    cp_attn_lse,
    cp_group,
    is_lse_base_on_e=True,
    cuda_graph_buffers=None,
    comm_backend="a2a",
):
    """SGLang's DCP reduce of an MLA layer's partials (pack, all-to-all, LSE combine) as the existing
    kimi_k3_dcp_verify_exchange@1.0 launch when the call is Kimi-K3.1's DSA layer's: 96 heads of 128 values (it
    V-projects every head before the merge), DCP 8 on the default group's ranks, natural-log LSE, up to 128 rows.
    Everything else stays with SGLang."""
    import torch

    if (
        comm_backend != "a2a"
        or not bool(is_lse_base_on_e)
        or cuda_graph_buffers is not None
        or not isinstance(cp_attn_out, torch.Tensor)
        or not isinstance(cp_attn_lse, torch.Tensor)
        or not cp_attn_out.is_cuda
        or cp_attn_out.dtype != torch.bfloat16
        or cp_attn_out.dim() != 3
        or cp_attn_out.shape[1:] != (96, 128)
        or not (1 <= cp_attn_out.shape[0] <= 128)
        or not cp_attn_out.is_contiguous()
        or cp_attn_lse.dtype != torch.float32
        or cp_attn_lse.shape != (cp_attn_out.shape[0], 96)
        or not cp_attn_lse.is_contiguous()
        or cp_attn_lse.device != cp_attn_out.device
    ):
        return FallbackReason.OUT_OF_CONTRACT
    empty_rows = _EMPTY_ROWS.get(cp_attn_out.device)
    if empty_rows is None or not _default_group_of_eight(cp_group):
        return FallbackReason.OUT_OF_CONTRACT
    from aklr.plugins.sglang.models.kimi_k3.api import kimi_k3_dcp_verify_exchange

    rows, head_dim = cp_attn_out.shape[0], cp_attn_out.shape[2]
    out = cp_attn_out.new_empty((rows, 12, head_dim))
    empty = empty_rows[:rows]
    result = kimi_k3_dcp_verify_exchange(
        part=cp_attn_out,
        lse=cp_attn_lse,
        empty=empty,
        tp_size=8,
        base_e=True,
        out=out,
        storage="strided_rows",
    )
    if isinstance(result, FallbackReason):
        return result
    return out


def _default_group_of_eight(cp_group) -> bool:
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_world_size() != 8:
        return False
    ranks = getattr(cp_group, "ranks", None)
    if ranks is not None and list(ranks) != list(range(8)):
        return False
    if getattr(cp_group, "world_size", None) != 8:
        return False
    return getattr(cp_group, "rank_in_group", None) == dist.get_rank()
