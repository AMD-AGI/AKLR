# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# _prep_kernel carries the bodies of vLLM's _expand_idx_mapping_kernel, _prepare_pos_seq_lens_kernel,
# _combine_sampled_and_draft_tokens_kernel (vllm/v1/worker/gpu/input_batch.py), _gather_block_tables_kernel and
# _compute_slot_mappings_kernel (vllm/v1/worker/gpu/block_table.py), and _load_ptr (buffer_utils.py), from the vLLM
# project (Apache-2.0, Copyright contributors to the vLLM project), as the nightly below has them.

"""Ergo's target input preparation in one host-to-device copy and one launch, a route with no op behind it.

Each decode step vLLM's ``GPUModelRunner.prepare_inputs`` copies the batch's request slots (``idx_mapping``), its
``cu_num_logits`` and its ``query_start_loc`` to the GPU (three ``async_tensor_h2d``) and launches three Triton kernels
(``expand_idx_mapping``, ``prepare_pos_seq_lens``, ``combine_sampled_and_draft_tokens``); ``prepare_attn`` then launches
two more (``BlockTables.gather_block_tables`` / ``compute_slot_mappings``). The two run back to back in
``execute_model``, outside the CUDA graph, and nothing on the GPU reads their outputs in between. On 8 x MI355X at one
request (7 rows) the copies take 28.4 us a step without the profiler (each one's caching-allocator event costs as much
as the copy) and the five kernels 16.6.

The routes keep vLLM's own code for both methods and defer what reaches the GPU: while they run, each copy is kept on
the host (its values taken at the call) into the tensor vLLM is handed, and each kernel call is kept with the
tensors it was given (the outputs it allocates handed out empty). At the end of ``prepare_attn`` the copies go over as
one, and ``_prep_kernel`` does what the five kernels do, into the same tensors, in one launch: 64 against 37 us a
step with the copies merged (the five into one: 12.8 us; into one copy: 19.4). Where what was kept is not what the
decode step of a speculating batch calls (one ``prepare_inputs`` then one ``prepare_attn`` of its batch, the three
copies of integers and the five calls on them), the kept calls run as vLLM's, in order, into the same tensors.

The routes take a decode step of a speculating batch (drafts scheduled) with no prefill, no context parallelism, no
adaptive verification, no fast prefill and no R-SWA prompt lengths: the steps whose ``prepare_inputs`` makes no other
GPU call. Any other step is vLLM's. ``AKLR_DISABLE=ergo_input_prep@1.0`` turns them off (the id names them for that
alone)."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np
import torch
import triton
import triton.language as tl

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import original, vllm_route

__all__ = ["ROUTE_ID", "forget", "launch", "replay"]

# what AKLR_DISABLE names the routes by
ROUTE_ID = "ergo_input_prep@1.0"

_MR = "vllm.v1.worker.gpu.model_runner"
_RUNNER = f"{_MR}.GPUModelRunner"
_TABLES = "vllm.v1.worker.gpu.block_table.BlockTables"
# the ROCm nightly 44d15cc4 with Ergo's AMD path (vllm/vllm-openai-rocm:amazon-fmr-ergo-36a9c105)
_ERGO_NIGHTLY = "0.35.0rc1.dev928"
# the kernels' block of the slot-mapping and block-table loops (vLLM's TRITON_BLOCK_SIZE / BLOCK_SIZE)
_BLOCK = 1024

_LOCAL = threading.local()


@dataclass
class _Copy:
    """One ``async_tensor_h2d``: its values as the copy would carry them, and the GPU tensor they go into."""

    values: torch.Tensor  # on the host, in the destination's dtype
    dest: torch.Tensor


@dataclass
class _Kept:
    runner: object
    copies: list[_Copy] = field(default_factory=list)
    calls: list[tuple[str, tuple]] = field(default_factory=list)
    batch: object = None
    phase: str = "inputs"


def forget() -> None:
    """Forget a step's kept copies and calls without making them, as in a new process. For tests, never under a running
    model."""
    _LOCAL.kept = None


def _kept() -> _Kept | None:
    return getattr(_LOCAL, "kept", None)


def _declined(runner, scheduler_output, batch_req_state) -> FallbackReason | None:
    if ROUTE_ID in env.disabled_contracts():
        return FallbackReason.DISABLED
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return FallbackReason.OUT_OF_CONTRACT
    if getattr(runner, "pcp_manager", None) is not None or getattr(runner, "fast_prefill", None) is not None:
        return FallbackReason.OUT_OF_CONTRACT
    if getattr(runner, "adaptive_verification", None) is not None:
        return FallbackReason.OUT_OF_CONTRACT
    if getattr(runner.model_config, "rswa_window", None) is not None:
        return FallbackReason.OUT_OF_CONTRACT
    if batch_req_state.has_prefill or not scheduler_output.scheduled_spec_decode_tokens:
        return FallbackReason.OUT_OF_CONTRACT
    tables = runner.block_tables
    if tables.num_kv_cache_groups == 0 or tables.cp_size != 1:
        return FallbackReason.OUT_OF_CONTRACT
    return None


@vllm_route(
    f"{_RUNNER}.execute_model", f"{_RUNNER}.prepare_inputs", versions=(_ERGO_NIGHTLY,), group=ROUTE_ID
)
def _prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras):
    """vLLM's prepare_inputs with its copies and kernels kept for the end of prepare_attn."""
    declined = _declined(self, scheduler_output, batch_req_state)
    if declined is not None:
        return declined
    _settle()  # one an earlier step left (its prepare_attn not called): vLLM's, before this step's
    kept = _Kept(runner=self)
    _LOCAL.kept = kept
    try:
        batch = original(_prepare_inputs)(
            self, scheduler_output, batch_req_state, batch_desc, num_active_loras
        )
    except BaseException:
        _LOCAL.kept = None
        replay(kept)
        raise
    kept.batch, kept.phase = batch, "between"
    if [name for name, _ in kept.calls] != ["expand", "pos", "combine"] or len(kept.copies) != 3:
        _LOCAL.kept = None
        replay(kept)
    return batch


@vllm_route(f"{_RUNNER}.execute_model", f"{_RUNNER}.prepare_attn", versions=(_ERGO_NIGHTLY,), group=ROUTE_ID)
def _prepare_attn(self, input_batch):
    """vLLM's prepare_attn with its two kernels kept, then the step's one copy and one launch."""
    kept = _kept()
    if kept is None or kept.runner is not self or kept.batch is not input_batch:
        _settle()
        return FallbackReason.OUT_OF_CONTRACT
    kept.phase = "attn"
    try:
        result = original(_prepare_attn)(self, input_batch)
    finally:
        _LOCAL.kept = None
    if [name for name, _ in kept.calls] != ["expand", "pos", "combine", "gather", "slot"] or not launch(kept):
        replay(kept)
    return result


@vllm_route(f"{_RUNNER}.prepare_inputs", f"{_MR}.async_tensor_h2d", versions=(_ERGO_NIGHTLY,), group=ROUTE_ID)
def _async_tensor_h2d(data, device=None, dtype=None, out=None):
    """A copy prepare_inputs makes: its values kept on the host, the tensor they go into handed out."""
    kept = _kept()
    if kept is None or kept.phase != "inputs" or not isinstance(data, np.ndarray):
        return FallbackReason.OUT_OF_CONTRACT
    if dtype is None and out is not None:
        dtype = out.dtype
    values = torch.from_numpy(np.array(data, copy=True))
    values = values.to(dtype) if dtype is not None else values
    if out is not None:
        if out.dtype != values.dtype or out.shape != values.shape or not out.is_contiguous():
            return FallbackReason.OUT_OF_CONTRACT
        dest = out
    else:
        if device is None:
            return FallbackReason.OUT_OF_CONTRACT
        dest = torch.empty(values.shape, dtype=values.dtype, device=device)
    kept.copies.append(_Copy(values, dest))
    return dest


@vllm_route(
    f"{_RUNNER}.prepare_inputs", f"{_MR}.expand_idx_mapping", versions=(_ERGO_NIGHTLY,), group=ROUTE_ID
)
def expand_idx_mapping(idx_mapping, total_num_logits, cu_num_logits, max_expand_len):
    kept = _kept()
    if kept is None or kept.phase != "inputs":
        return FallbackReason.OUT_OF_CONTRACT
    expanded_idx_mapping = idx_mapping.new_empty(total_num_logits)
    expanded_local_pos = torch.empty(total_num_logits, dtype=torch.int32, device=idx_mapping.device)
    kept.calls.append(
        ("expand", (idx_mapping, cu_num_logits, max_expand_len, expanded_idx_mapping, expanded_local_pos))
    )
    return expanded_idx_mapping, expanded_local_pos


@vllm_route(
    f"{_RUNNER}.prepare_inputs", f"{_MR}.prepare_pos_seq_lens", versions=(_ERGO_NIGHTLY,), group=ROUTE_ID
)
def prepare_pos_seq_lens(idx_mapping, query_start_loc, num_computed_tokens, pos, seq_lens):
    kept = _kept()
    if kept is None or kept.phase != "inputs":
        return FallbackReason.OUT_OF_CONTRACT
    kept.calls.append(("pos", (idx_mapping, query_start_loc, num_computed_tokens, pos, seq_lens)))
    return None


@vllm_route(
    f"{_RUNNER}.prepare_inputs",
    f"{_MR}.combine_sampled_and_draft_tokens",
    versions=(_ERGO_NIGHTLY,),
    group=ROUTE_ID,
)
def combine_sampled_and_draft_tokens(
    input_ids,
    idx_mapping,
    last_sampled_tokens,
    query_start_loc,
    seq_lens,
    prefill_len,
    draft_tokens,
    cu_num_logits,
    num_logits,
    num_new_sampled_tokens=1,
):
    kept = _kept()
    if kept is None or kept.phase != "inputs" or num_new_sampled_tokens not in (0, 1):
        return FallbackReason.OUT_OF_CONTRACT
    logits_indices = torch.empty(num_logits, dtype=torch.int64, device=input_ids.device)
    kept.calls.append(
        (
            "combine",
            (
                input_ids,
                idx_mapping,
                last_sampled_tokens,
                query_start_loc,
                seq_lens,
                prefill_len,
                draft_tokens,
                cu_num_logits,
                logits_indices,
                num_new_sampled_tokens,
            ),
        )
    )
    return logits_indices


@vllm_route(
    f"{_RUNNER}.prepare_attn", f"{_TABLES}.gather_block_tables", versions=(_ERGO_NIGHTLY,), group=ROUTE_ID
)
def gather_block_tables(
    self, idx_mapping, num_reqs_padded, out=None, out_ptrs=None, num_computed_tokens=None
):
    kept = _kept()
    if kept is None or kept.phase != "attn" or out is not None or self.num_kv_cache_groups == 0:
        return FallbackReason.OUT_OF_CONTRACT
    # vLLM's bookkeeping, as gather_block_tables does it before its launch
    mask_sliding_window = self.has_sliding_window_groups and num_computed_tokens is not None
    if not mask_sliding_window:
        num_computed_tokens = self.sliding_window_reach
    num_reqs = idx_mapping.shape[0]
    num_rows = max(num_reqs_padded, self._num_dirty_rows)
    self._num_dirty_rows = num_reqs
    kept.calls.append(("gather", (self, idx_mapping, num_rows, num_computed_tokens, mask_sliding_window)))
    return tuple(bt[:num_reqs_padded] for bt in self.input_block_tables)


@vllm_route(
    f"{_RUNNER}.prepare_attn", f"{_TABLES}.compute_slot_mappings", versions=(_ERGO_NIGHTLY,), group=ROUTE_ID
)
def compute_slot_mappings(self, idx_mapping, query_start_loc, positions, num_tokens_padded, out=None):
    kept = _kept()
    if kept is None or kept.phase != "attn" or out is not None or self.num_kv_cache_groups == 0:
        return FallbackReason.OUT_OF_CONTRACT
    kept.calls.append(("slot", (self, idx_mapping, query_start_loc, positions)))
    return self.slot_mappings[:, :num_tokens_padded]


def _settle() -> None:
    """A step's kept calls that will not be launched together: vLLM's, now."""
    kept = _kept()
    _LOCAL.kept = None
    if kept is not None:
        replay(kept)


def replay(kept: _Kept) -> None:
    """The kept copies and calls as vLLM makes them, in order, into the tensors already handed out."""
    from vllm.utils.torch_utils import async_tensor_h2d
    from vllm.v1.worker.gpu import block_table, input_batch

    for copy in kept.copies:
        async_tensor_h2d(copy.values.numpy(), dtype=copy.dest.dtype, out=copy.dest)
    for name, args in kept.calls:
        if name == "expand":
            idx_mapping, cu_num_logits, max_expand_len, expanded_idx_mapping, expanded_local_pos = args
            input_batch._expand_idx_mapping_kernel[(idx_mapping.shape[0],)](
                idx_mapping,
                expanded_idx_mapping,
                expanded_local_pos,
                cu_num_logits,
                BLOCK_SIZE=triton.next_power_of_2(max_expand_len),
            )
        elif name == "pos":
            original(prepare_pos_seq_lens)(*args)
        elif name == "combine":
            (
                input_ids,
                idx_mapping,
                last_sampled_tokens,
                query_start_loc,
                seq_lens,
                prefill_len,
                draft_tokens,
                cu_num_logits,
                logits_indices,
                num_new,
            ) = args
            input_batch._combine_sampled_and_draft_tokens_kernel[(idx_mapping.shape[0],)](
                input_ids,
                idx_mapping,
                last_sampled_tokens,
                query_start_loc,
                seq_lens,
                prefill_len,
                draft_tokens,
                draft_tokens.stride(0),
                cu_num_logits,
                logits_indices,
                NUM_NEW_SAMPLED_TOKENS=num_new,
                BLOCK_SIZE=triton.next_power_of_2(draft_tokens.shape[-1] + num_new),
            )
        elif name == "gather":
            tables, idx_mapping, num_rows, num_computed_tokens, mask_sliding_window = args
            block_table._gather_block_tables_kernel[(tables.num_kv_cache_groups, num_rows)](
                idx_mapping,
                tables.block_table_ptrs,
                tables.input_block_table_ptrs,
                tables.block_table_strides,
                tables.num_blocks.gpu,
                tables.num_blocks.gpu.stride(0),
                idx_mapping.shape[0],
                num_computed_tokens,
                tables.sliding_window_reach,
                tables.block_sizes_tensor,
                MASK_SLIDING_WINDOW=mask_sliding_window,
                BLOCK_SIZE=_BLOCK,
            )
        else:
            tables, idx_mapping, query_start_loc, positions = args
            original(compute_slot_mappings)(
                tables, idx_mapping, query_start_loc, positions, positions.shape[0]
            )


def launch(kept: _Kept) -> bool:
    """The step's copies as one and its five kernels as one launch; False, launching nothing, where the kept calls
    are not on what the copies carry as the decode step's are."""
    from vllm.utils.torch_utils import async_tensor_h2d
    from vllm.v1.attention.backends.utils import PAD_SLOT_ID

    (_, expand), (_, pos), (_, combine), (_, gather), (_, slot) = kept.calls
    idx, cu, qsl = (copy.dest for copy in kept.copies)
    e_idx, e_cu, max_expand_len, expanded_idx_mapping, expanded_local_pos = expand
    p_idx, p_qsl, num_computed, positions, seq_lens = pos
    (
        input_ids,
        c_idx,
        last_sampled,
        c_qsl,
        c_seq_lens,
        prefill_len,
        draft_tokens,
        c_cu,
        logits_indices,
        num_new,
    ) = combine
    tables, g_idx, num_rows, g_computed, mask_sliding_window = gather
    s_tables, s_idx, s_qsl, s_positions = slot
    num_reqs = idx.shape[0]
    if not (
        idx.dtype == torch.int64
        and cu.dtype == torch.int32
        and qsl.dtype == torch.int32
        and all(t is idx for t in (e_idx, p_idx, c_idx, g_idx, s_idx))
        and e_cu is cu
        and c_cu is cu
        and cu.shape[0] == num_reqs + 1
        and s_tables is tables
        and all(_view_of(t, qsl) and t.shape[0] > num_reqs for t in (p_qsl, c_qsl, s_qsl))
        and _view_of(c_seq_lens, seq_lens)
        and _view_of(s_positions, positions)
        and all(c.values.dtype in (torch.int32, torch.int64) for c in kept.copies)
    ):
        return False
    packed = np.concatenate([c.values.numpy().astype(np.int64) for c in kept.copies])
    words = async_tensor_h2d(packed, device=idx.device)
    groups = tables.num_kv_cache_groups
    grid = (num_reqs + 1 + groups + groups * max(num_rows - num_reqs, 0),)
    _prep_kernel[grid](
        words,
        idx,
        cu,
        qsl,
        qsl.shape[0],
        positions,
        seq_lens,
        num_computed,
        seq_lens.shape[0],
        input_ids,
        last_sampled,
        prefill_len,
        draft_tokens,
        draft_tokens.stride(0),
        logits_indices,
        expanded_idx_mapping,
        expanded_local_pos,
        tables.block_table_ptrs,
        tables.input_block_table_ptrs,
        tables.block_table_strides,
        tables.num_blocks.gpu,
        tables.num_blocks.gpu.stride(0),
        g_computed,
        tables.sliding_window_reach,
        tables.block_sizes_tensor,
        num_rows,
        tables.slot_mapping_enabled,
        tables.slot_mappings,
        tables.slot_mappings.stride(0),
        tables.slot_mappings.shape[1],
        num_reqs,
        GROUPS=groups,
        NUM_NEW=num_new,
        COMBINE_BLOCK=triton.next_power_of_2(draft_tokens.shape[-1] + num_new),
        EXPAND_BLOCK=triton.next_power_of_2(max_expand_len),
        MASK_SLIDING_WINDOW=mask_sliding_window,
        PAD_ID=PAD_SLOT_ID,
        BLOCK=_BLOCK,
    )
    return True


def _view_of(view: torch.Tensor, whole: torch.Tensor) -> bool:
    """Whether ``view`` is the leading part of ``whole``: the same storage, offset and stride."""
    return (
        view.data_ptr() == whole.data_ptr()
        and view.dtype == whole.dtype
        and view.dim() == 1
        and whole.dim() == 1
        and view.stride(0) == whole.stride(0) == 1
        and view.shape[0] <= whole.shape[0]
    )


@triton.jit
def _load_ptr(ptr_to_ptr, elem_dtype):
    ptr = tl.load(ptr_to_ptr)
    ptr = tl.cast(ptr, tl.pointer_type(elem_dtype))
    return tl.multiple_of(ptr, 16)


@triton.jit
def _request(
    pid, words_ptr, R, pos_ptr, seq_lens_ptr, num_computed_ptr, input_ids_ptr, last_sampled_ptr, prefill_len_ptr,
    draft_tokens_ptr, draft_tokens_stride, logits_indices_ptr, expanded_idx_ptr, expanded_pos_ptr, src_tables_ptr,
    dst_tables_ptr, table_strides_ptr, num_blocks_ptr, num_blocks_stride, gather_computed_ptr, reach_ptr,
    block_sizes_ptr, mapping_enabled_ptr, slot_ptr, slot_stride,
    GROUPS: tl.constexpr, NUM_NEW: tl.constexpr, COMBINE_BLOCK: tl.constexpr, EXPAND_BLOCK: tl.constexpr,
    MASK_SLIDING_WINDOW: tl.constexpr, PAD_ID: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    """Request ``pid``: its expand_idx_mapping, prepare_pos_seq_lens, combine_sampled_and_draft_tokens, and its
    block-table row and slot mappings in every group."""
    req_state_idx = tl.load(words_ptr + pid)
    cu_start = tl.load(words_ptr + R + pid).to(tl.int32)
    cu_end = tl.load(words_ptr + R + pid + 1).to(tl.int32)
    start = tl.load(words_ptr + 2 * R + 1 + pid).to(tl.int32)
    end = tl.load(words_ptr + 2 * R + 1 + pid + 1).to(tl.int32)

    # _expand_idx_mapping_kernel
    eblock = tl.arange(0, EXPAND_BLOCK)
    emask = eblock < cu_end - cu_start
    tl.store(expanded_idx_ptr + cu_start + eblock, req_state_idx, mask=emask)
    tl.store(expanded_pos_ptr + cu_start + eblock, eblock, mask=emask)

    # _prepare_pos_seq_lens_kernel
    num_computed = tl.load(num_computed_ptr + req_state_idx)
    query_len = end - start
    seq_len = num_computed + query_len
    tl.store(seq_lens_ptr + pid, seq_len)
    for i in tl.range(0, query_len, BLOCK):
        block = i + tl.arange(0, BLOCK)
        tl.store(pos_ptr + start + block, num_computed + block, mask=block < query_len)

    # _combine_sampled_and_draft_tokens_kernel (seq_len as stored above)
    num_logits = cu_end - cu_start
    num_draft_tokens = num_logits - NUM_NEW
    cblock = tl.arange(0, COMBINE_BLOCK)
    logits_start = end - num_logits
    tl.store(logits_indices_ptr + cu_start + cblock, logits_start + cblock, mask=cblock < num_logits)
    prefill_len = tl.load(prefill_len_ptr + req_state_idx)
    if seq_len > prefill_len:
        first_logit_seq_pos = seq_len - num_logits
        if NUM_NEW > 0 and first_logit_seq_pos >= prefill_len:
            last_token_id = tl.load(last_sampled_ptr + req_state_idx)
            tl.store(input_ids_ptr + logits_start, last_token_id)
        if num_draft_tokens > 0:
            dmask = cblock < num_draft_tokens
            draft = tl.load(draft_tokens_ptr + req_state_idx * draft_tokens_stride + cblock, mask=dmask)
            tl.store(input_ids_ptr + end - num_draft_tokens + cblock, draft, mask=dmask)

    for g in tl.static_range(GROUPS):
        stride = tl.load(table_strides_ptr + g)
        src_table = _load_ptr(src_tables_ptr + g, tl.int32)
        # _gather_block_tables_kernel, row pid
        dst_row = _load_ptr(dst_tables_ptr + g, tl.int32) + pid * stride
        num_blocks = tl.load(num_blocks_ptr + g * num_blocks_stride + req_state_idx)
        src_row = src_table + req_state_idx * stride
        num_null = 0
        if MASK_SLIDING_WINDOW:
            reach = tl.load(reach_ptr + g)
            first_pos = tl.load(gather_computed_ptr + req_state_idx)
            gblock_size = tl.load(block_sizes_ptr + g)
            num_null = tl.where(reach > 0, tl.maximum(first_pos - reach, 0) // gblock_size, 0)
        for i in tl.range(0, num_blocks, BLOCK):
            offset = i + tl.arange(0, BLOCK)
            block_ids = tl.load(src_row + offset, mask=(offset >= num_null) & (offset < num_blocks), other=0)
            tl.store(dst_row + offset, block_ids, mask=offset < num_blocks)
        # _compute_slot_mappings_kernel, request pid, no context parallelism (positions as stored above)
        kv_block_size = tl.load(block_sizes_ptr + g)
        mapping_enabled = tl.load(mapping_enabled_ptr + g)
        is_real_req = req_state_idx >= 0
        for i in range(start, end, BLOCK):
            offset = i + tl.arange(0, BLOCK)
            positions = tl.where(offset < end, (num_computed + (offset - start)).to(tl.int64), 0)
            block_indices = tl.where(mapping_enabled, positions // kv_block_size, 0)
            block_offsets = positions % kv_block_size
            block_numbers = tl.load(
                src_table + req_state_idx * stride + block_indices, mask=is_real_req, other=0
            )
            slot_ids = block_numbers * kv_block_size + block_offsets
            slot_ids = tl.where(mapping_enabled & is_real_req, slot_ids, PAD_ID)
            tl.store(slot_ptr + g * slot_stride + offset, slot_ids, mask=offset < end)


@triton.jit
def _tail(words_ptr, R, idx_ptr, cu_ptr, qsl_ptr, Q, seq_lens_ptr, max_num_reqs, BLOCK: tl.constexpr):
    """prepare_pos_seq_lens' padding, and the copies into vLLM's three tensors."""
    # _prepare_pos_seq_lens_kernel's padding
    for i in tl.range(R, max_num_reqs, BLOCK):
        block = i + tl.arange(0, BLOCK)
        tl.store(seq_lens_ptr + block, 0, mask=block < max_num_reqs)
    # the three copies' destinations
    for i in tl.range(0, R, BLOCK):
        block = i + tl.arange(0, BLOCK)
        tl.store(idx_ptr + block, tl.load(words_ptr + block, mask=block < R), mask=block < R)
    for i in tl.range(0, R + 1, BLOCK):
        block = i + tl.arange(0, BLOCK)
        tl.store(
            cu_ptr + block,
            tl.load(words_ptr + R + block, mask=block < R + 1).to(tl.int32),
            mask=block < R + 1,
        )
    for i in tl.range(0, Q, BLOCK):
        block = i + tl.arange(0, BLOCK)
        tl.store(
            qsl_ptr + block,
            tl.load(words_ptr + 2 * R + 1 + block, mask=block < Q).to(tl.int32),
            mask=block < Q,
        )


@triton.jit
def _slot_padding(
    g, words_ptr, R, slot_ptr, slot_stride, max_num_tokens, PAD_ID: tl.constexpr, BLOCK: tl.constexpr
):
    """compute_slot_mappings' padding of group ``g``: past the batch's tokens."""
    actual_num_tokens = tl.load(words_ptr + 2 * R + 1 + R).to(tl.int32)
    for i in range(actual_num_tokens, max_num_tokens, BLOCK):
        offset = i + tl.arange(0, BLOCK)
        tl.store(slot_ptr + g * slot_stride + offset, PAD_ID, mask=offset < max_num_tokens)


@triton.jit
def _cleared_row(g, row, dst_tables_ptr, table_strides_ptr, BLOCK: tl.constexpr):
    """A row past the batch that gather_block_tables clears, in group ``g``."""
    stride = tl.load(table_strides_ptr + g)
    dst_row = _load_ptr(dst_tables_ptr + g, tl.int32) + row * stride
    for i in tl.range(0, stride, BLOCK):
        offset = i + tl.arange(0, BLOCK)
        tl.store(dst_row + offset, 0, mask=offset < stride)


@triton.jit
def _prep_kernel(
    words_ptr,  # int64 [R | R + 1 | Q]: the step's idx_mapping, cu_num_logits and query_start_loc, as copied
    idx_ptr,  # int64 [R]: vLLM's idx_mapping
    cu_ptr,  # int32 [R + 1]: vLLM's cu_num_logits
    qsl_ptr,  # int32 [Q]: the runner's query_start_loc
    Q,
    pos_ptr,
    seq_lens_ptr,
    num_computed_ptr,
    max_num_reqs,
    input_ids_ptr,
    last_sampled_ptr,
    prefill_len_ptr,
    draft_tokens_ptr,
    draft_tokens_stride,
    logits_indices_ptr,
    expanded_idx_ptr,
    expanded_pos_ptr,
    src_tables_ptr,  # [GROUPS] the request slots' block tables (vLLM's block_table_ptrs)
    dst_tables_ptr,  # [GROUPS] the batch's (input_block_table_ptrs)
    table_strides_ptr,
    num_blocks_ptr,
    num_blocks_stride,
    gather_computed_ptr,
    reach_ptr,
    block_sizes_ptr,
    num_rows,
    mapping_enabled_ptr,
    slot_ptr,
    slot_stride,
    max_num_tokens,
    R,
    GROUPS: tl.constexpr,
    NUM_NEW: tl.constexpr,
    COMBINE_BLOCK: tl.constexpr,
    EXPAND_BLOCK: tl.constexpr,
    MASK_SLIDING_WINDOW: tl.constexpr,
    PAD_ID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Programs 0 .. R - 1: a request's expand_idx_mapping, prepare_pos_seq_lens, combine_sampled_and_draft_tokens,
    and its block-table row and slot mappings in every group. Program R: prepare_pos_seq_lens' padding, and the copies
    into vLLM's three tensors. Then a program a group for compute_slot_mappings' padding, and one for each (group, row)
    gather_block_tables clears."""
    pid = tl.program_id(0)
    if pid < R:
        _request(
            pid, words_ptr, R, pos_ptr, seq_lens_ptr, num_computed_ptr, input_ids_ptr, last_sampled_ptr,
            prefill_len_ptr, draft_tokens_ptr, draft_tokens_stride, logits_indices_ptr, expanded_idx_ptr,
            expanded_pos_ptr, src_tables_ptr, dst_tables_ptr, table_strides_ptr, num_blocks_ptr, num_blocks_stride,
            gather_computed_ptr, reach_ptr, block_sizes_ptr, mapping_enabled_ptr, slot_ptr, slot_stride,
            GROUPS, NUM_NEW, COMBINE_BLOCK, EXPAND_BLOCK, MASK_SLIDING_WINDOW, PAD_ID, BLOCK,
        )  # fmt: skip
    elif pid == R:
        _tail(words_ptr, R, idx_ptr, cu_ptr, qsl_ptr, Q, seq_lens_ptr, max_num_reqs, BLOCK)
    elif pid < R + 1 + GROUPS:
        _slot_padding(pid - R - 1, words_ptr, R, slot_ptr, slot_stride, max_num_tokens, PAD_ID, BLOCK)
    else:
        k = pid - R - 1 - GROUPS
        _cleared_row(k % GROUPS, R + k // GROUPS, dst_tables_ptr, table_strides_ptr, BLOCK)
