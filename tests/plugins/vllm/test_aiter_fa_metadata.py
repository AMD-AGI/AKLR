# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The AITER FA metadata route on CPU, with a stand-in for vLLM's build that reads the lengths as vLLM's does (one
``seq_lens.cpu()`` for a batch with prompt rows, read past the decodes): the build the route runs gets the host
bound, makes no copy, and hands the device lengths on; each builder's first batch the route can take is checked
against vLLM's copy once, and a difference there leaves that builder with vLLM. A batch vLLM makes up (no row
reported as prefilling) is left to vLLM and does not stand in for that check."""

import dataclasses
import types

import pytest
import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.layers import aiter_fa_metadata

CALLEE = "vllm.v1.attention.backends.rocm_aiter_fa.AiterFlashAttentionMetadataBuilder.build"
(BUILD,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)
assert BUILD.__module__ == aiter_fa_metadata.__name__

THRESHOLD = 8  # one row and 7 draft tokens


class DeviceLens:
    """The device's seq_lens as build sees them: ``cpu()`` is the blocking copy, counted."""

    def __init__(self, values):
        self.values = torch.tensor(values, dtype=torch.int32)
        self.shape, self.dtype = self.values.shape, self.values.dtype
        self.copies = 0

    def cpu(self):
        self.copies += 1
        return self.values.clone()


@dataclasses.dataclass
class Meta:
    """The fields of vLLM's CommonAttentionMetadata the route and the stand-in build read."""

    seq_lens: object
    seq_lens_cpu_upper_bound: torch.Tensor | None
    query_start_loc_cpu: torch.Tensor
    max_query_len: int
    num_actual_tokens: int
    is_prefilling: torch.Tensor | None

    def replace(self, **kwargs):
        return dataclasses.replace(self, **kwargs)


def meta_of(query_lens, seq_lens, bound=None, prefilling=None):
    """A batch of the runner's: the rows longer than a decode are prompt rows of prefilling requests, unless
    ``prefilling`` says which rows are."""
    starts = torch.zeros(len(query_lens) + 1, dtype=torch.int32)
    starts[1:] = torch.tensor(query_lens).cumsum(0)
    return Meta(
        seq_lens=DeviceLens(seq_lens),
        seq_lens_cpu_upper_bound=torch.tensor(seq_lens if bound is None else bound, dtype=torch.int32),
        query_start_loc_cpu=starts,
        max_query_len=max(query_lens),
        num_actual_tokens=int(starts[-1]),
        is_prefilling=torch.tensor([n > THRESHOLD for n in query_lens] if prefilling is None else prefilling),
    )


def made_up(num_reqs, num_tokens):
    """The batch vLLM's ``InputBatch.make_dummy`` makes for warm-up, profiling and capture: the tokens spread over
    the rows, the lengths and their bound both filled from those counts, no row prefilling."""
    query_lens = [num_tokens // num_reqs + (i >= num_reqs - num_tokens % num_reqs) for i in range(num_reqs)]
    return meta_of(query_lens, query_lens, prefilling=[False] * num_reqs)


def vllms_build(builder, common_prefix_len, common_attn_metadata, fast_build=False):
    """What vLLM's build does with the lengths: one host copy for a batch with prompt rows, read past the decodes,
    and the lengths it was given handed on."""
    starts = common_attn_metadata.query_start_loc_cpu
    prompt = (starts[1:] - starts[:-1]) > builder.reorder_batch_threshold
    host = common_attn_metadata.seq_lens.cpu() if bool(prompt.any()) else None
    num_decodes = int(prompt.int().argmax()) if host is not None else len(prompt)
    builder.built.append(common_attn_metadata)
    return types.SimpleNamespace(
        seq_lens=common_attn_metadata.seq_lens,
        prompt_seq_lens=None if host is None else host[num_decodes:].tolist(),
    )


@pytest.fixture
def builder(monkeypatch):
    monkeypatch.setattr(aiter_fa_metadata, "original", lambda route: vllms_build)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return types.SimpleNamespace(reorder_batch_threshold=THRESHOLD, built=[])


# 47 decodes of one row and 7 drafts (their bound assumes every draft is accepted), then the rest of a prompt
DECODES = [8] * 47
DECODE_LENS = [4000 + 13 * i for i in range(47)]
OPTIMISTIC = [n + 7 for n in DECODE_LENS]
TAIL = (DECODES + [376], DECODE_LENS + [8192 + 376], OPTIMISTIC + [8192 + 376])


def test_build_reads_the_host_bound_and_its_metadata_keeps_the_device_lengths(builder):
    meta = meta_of(*TAIL)
    out = BUILD(builder, 0, meta)
    assert out.prompt_seq_lens == [8192 + 376]
    assert out.seq_lens is meta.seq_lens
    assert builder.built[0].seq_lens is meta.seq_lens_cpu_upper_bound
    assert meta.seq_lens.copies == 1  # the first batch's check
    again = meta_of(*TAIL)
    assert BUILD(builder, 0, again).prompt_seq_lens == [8192 + 376]
    assert again.seq_lens.copies == 0


def test_a_batch_of_prefills_and_extends_after_the_decodes(builder):
    query = [8, 8, 100, 2048, 512]
    lens = [900, 1700, 6100, 2048, 512]
    meta = meta_of(query, lens, [907, 1707, 6100, 2048, 512])
    assert BUILD(builder, 0, meta).prompt_seq_lens == [6100, 2048, 512]
    assert aiter_fa_metadata.host_seq_lens(meta, THRESHOLD)[1] == 2


def test_a_builder_whose_bound_differs_on_a_prompt_row_keeps_vllms_copy(builder):
    query, lens, bound = TAIL
    meta = meta_of(query, lens, bound[:-1] + [bound[-1] + 1])
    assert BUILD(builder, 0, meta) is FallbackReason.INACCURATE
    later = meta_of(*TAIL)
    assert BUILD(builder, 0, later) is FallbackReason.INACCURATE
    assert later.seq_lens.copies == 0 and builder.built == []
    # another builder checks its own first batch
    other = types.SimpleNamespace(reorder_batch_threshold=THRESHOLD, built=[])
    assert BUILD(other, 0, meta_of(*TAIL)).prompt_seq_lens == [8192 + 376]


def test_a_made_up_batch_is_left_to_vllm_and_does_not_stand_in_for_the_check(builder):
    """vLLM's warm-up runs reach build with long rows before the first prompt (``_dummy_run`` of the compile
    sizes, the capture warm-up pass, the adaptive-verification profile). Their lengths and bound are the same
    host numbers, so they would pass any check: the builder stays unchecked, and the first batch of the runner's
    is the one compared with vLLM's copy."""
    for dummy in (made_up(4, 8192), made_up(1, 512), made_up(48, 48 * 9)):
        assert BUILD(builder, 0, dummy) is FallbackReason.OUT_OF_CONTRACT
        assert dummy.seq_lens.copies == 0
    assert builder.built == []
    query, lens, bound = TAIL
    wrong = meta_of(query, lens, bound[:-1] + [bound[-1] + 1])
    assert BUILD(builder, 0, wrong) is FallbackReason.INACCURATE
    assert wrong.seq_lens.copies == 1 and builder.built == []


def test_a_made_up_batch_with_context_is_left_to_vllm(builder):
    """``set_dummy_context`` adds the same context to both tensors of a made-up batch."""
    dummy = meta_of([64] * 4, [1064] * 4, prefilling=[False] * 4)
    assert BUILD(builder, 0, dummy) is FallbackReason.OUT_OF_CONTRACT
    first = meta_of(*TAIL)
    assert BUILD(builder, 0, first).prompt_seq_lens == [8192 + 376]
    assert dummy.seq_lens.copies == 0 and first.seq_lens.copies == 1  # the check was still to come


def test_a_speculators_batch_is_left_to_vllm(builder):
    """A speculator gives the same builder class a bound of the target's plus the draft step and reports no row as
    prefilling: with a threshold under its query width its rows are long and their bound is not their length."""
    builder.reorder_batch_threshold = 1
    draft = meta_of([8, 8, 8], [900, 1700, 2500], [907, 1707, 2507], prefilling=[False] * 3)
    assert BUILD(builder, 0, draft) is FallbackReason.OUT_OF_CONTRACT
    assert draft.seq_lens.copies == 0 and builder.built == []


def test_a_batch_out_of_vllms_order_is_left_to_vllm(builder):
    """Build reads the lengths of every row past the first long one: a short row there (an optimistic bound) must
    not reach it."""
    meta = meta_of([8, 376, 8], [900, 8568, 1700], [907, 8568, 1707])
    assert BUILD(builder, 0, meta) is FallbackReason.OUT_OF_CONTRACT
    assert meta.seq_lens.copies == 0 and builder.built == []
    # a long row that is not a prefilling request's, after one that is
    meta = meta_of([8, 376, 300], [900, 8568, 4300], prefilling=[False, True, False])
    assert BUILD(builder, 0, meta) is FallbackReason.OUT_OF_CONTRACT


def test_a_builder_that_maps_the_verify_work_leaves_batches_with_decodes_to_vllm(builder):
    """vLLM 0.35.0's builder of layers on the GQA verify kernels (gfx950, an FP8 KV cache) maps the decodes' work
    from their device lengths, which the host bound overstates by the drafts not yet accepted: a batch with decodes
    is vLLM's; one of prompt rows alone has no decode to map."""
    vars(builder).update({"_verify_map_buffers": (torch.zeros(1), torch.zeros(1)), "_verify_kv_heads": 1})
    meta = meta_of(*TAIL)
    assert BUILD(builder, 0, meta) is FallbackReason.OUT_OF_CONTRACT
    assert meta.seq_lens.copies == 0 and builder.built == []
    prompts = meta_of([376, 512], [8192 + 376, 512])
    assert BUILD(builder, 0, prompts).prompt_seq_lens == [8192 + 376, 512]
    # a builder with no layer on those kernels maps nothing
    other = types.SimpleNamespace(reorder_batch_threshold=THRESHOLD, built=[])
    vars(other).update({"_verify_map_buffers": None, "_verify_kv_heads": None})
    assert BUILD(other, 0, meta_of(*TAIL)).prompt_seq_lens == [8192 + 376]


def test_aklr_disable_turns_the_route_off(builder, monkeypatch):
    monkeypatch.setenv("AKLR_DISABLE", f"{aiter_fa_metadata.ROUTE_ID},vllm_dcp_query_gather@1.0")
    env.reset_cache("AKLR_DISABLE")
    meta = meta_of(*TAIL)
    assert BUILD(builder, 0, meta) is FallbackReason.DISABLED
    assert meta.seq_lens.copies == 0 and builder.built == []
    # another route's id leaves this one on, and its first batch is checked then
    monkeypatch.setenv("AKLR_DISABLE", "vllm_dcp_query_gather@1.0")
    env.reset_cache("AKLR_DISABLE")
    meta = meta_of(*TAIL)
    assert BUILD(builder, 0, meta).prompt_seq_lens == [8192 + 376]
    assert meta.seq_lens.copies == 1


@pytest.mark.parametrize(
    "why",
    [
        "decodes only",
        "no host bound",
        "one-row decodes",
        "bound of another shape",
        "capture",
        "no threshold",
        "rows not reported",
        "rows reported on a device",
        "rows reported as numbers",
        "rows reported for a padded batch",
    ],
)
def test_batches_it_leaves_to_vllm(builder, monkeypatch, why):
    meta = meta_of(*TAIL)
    if why == "decodes only":
        meta = meta_of(DECODES, DECODE_LENS, OPTIMISTIC)
    elif why == "no host bound":
        meta.seq_lens_cpu_upper_bound = None
    elif why == "one-row decodes":
        meta = meta_of([1, 1, 300], [50, 60, 300])
    elif why == "bound of another shape":
        meta.seq_lens_cpu_upper_bound = torch.cat(
            [meta.seq_lens_cpu_upper_bound, torch.zeros(1, dtype=torch.int32)]
        )
    elif why == "rows not reported":
        meta.is_prefilling = None
    elif why == "rows reported on a device":
        meta.is_prefilling = types.SimpleNamespace(
            device=types.SimpleNamespace(type="cuda"), dtype=torch.bool, shape=meta.is_prefilling.shape
        )
    elif why == "rows reported as numbers":
        meta.is_prefilling = meta.is_prefilling.int()
    elif why == "rows reported for a padded batch":
        meta.is_prefilling = torch.cat([meta.is_prefilling, torch.zeros(1, dtype=torch.bool)])
    elif why == "capture":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    else:
        builder.reorder_batch_threshold = None
    assert BUILD(builder, 0, meta) is FallbackReason.OUT_OF_CONTRACT
    assert meta.seq_lens.copies == 0 and builder.built == []
