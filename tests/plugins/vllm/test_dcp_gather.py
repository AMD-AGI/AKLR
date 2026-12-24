# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DCP query all-gather route on CPU, with stand-ins for vLLM's DCP and TP groups: the TP group's gather it
asks for is laid out as the DCP group's all_gather(dim=1), byte for byte (bf16 and fp8 queries); what it does not
take goes back to vLLM, a TP gather of another shape too.

The route compares its first eager call in a process with the DCP group's own gather and reads AKLR_DISABLE once:
a gather that differs, or the variable, turns it off for the process, so neither is run here.

Then Kimi-K3's AITER MLA decode metadata (``mla_page_indices``): the flat page-index buffer filled up to the step's
bound, every entry past the expanded pages -1 as after vLLM's fill of the whole buffer.

Then the DCP merge route (``mla_dcp_combine``, around vLLM's ``dcp_a2a_lse_reduce``): what it cannot take goes back
to vLLM, alike on every rank; inside a graph capture, a head width no eager call set up is vLLM's (the op serves
graph captures only); a width's verdict at its set-up is kept, a group on two hosts, a device of fewer CUs than the
launch's workgroups and a micro-batched step are vLLM's. Its launch, its check and its warm-up need the group's GPUs, so none is run here."""

import sys
import types

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.layers import dcp
from aklr.plugins.vllm.models.kimi_k3 import mla_page_indices
from aklr.plugins.vllm.models.kimi_k3.mla_dcp_combine import api as dcp_combine

CALLEE = "vllm.distributed.parallel_state.GroupCoordinator.all_gather"
(GATHER,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)
assert GATHER.__module__ == dcp.__name__

W, M, H, D = 8, 10, 12, 576


class Gather:
    """A group's all_gather along a dim over every rank's input, as vLLM's communicators return it; ``calls`` counts
    them."""

    def __init__(self, ranks_inputs):
        self.ranks_inputs = ranks_inputs
        self.calls = 0

    def all_gather(self, input_, dim):
        self.calls += 1
        return torch.cat([x.contiguous().view(input_.dtype) for x in self.ranks_inputs], dim=dim)


def groups_of(monkeypatch, ranks_inputs, dcp_inputs=None, capturing=False):
    """(the DCP group, the TP group): the DCP group's own communicator gathers ``dcp_inputs`` (default: the same),
    the TP group's, with vLLM's aiter gather on, ``ranks_inputs``."""
    dcp_group = types.SimpleNamespace(
        world_size=W,
        ranks=list(range(W)),
        device_group=None,
        device_communicator=Gather(dcp_inputs or ranks_inputs),
    )
    gather = Gather(ranks_inputs)
    tp_group = types.SimpleNamespace(
        world_size=W,
        ranks=list(range(W)),
        device_communicator=types.SimpleNamespace(use_aiter_tp_all_gather=True),
        all_gather=gather.all_gather,
        gather=gather,
    )
    state = types.ModuleType("vllm.distributed.parallel_state")
    state.get_dcp_group = lambda: dcp_group
    state.get_tp_group = lambda: tp_group
    for name in ("vllm", "vllm.distributed"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", state)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, op=None, group=None: None)
    return dcp_group, tp_group


def inputs_of(dtype):
    torch.manual_seed(0)
    return [torch.randn(M, H, D).to(dtype) for _ in range(W)]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16", "fp8"])
def test_the_tp_groups_gather_lays_ranks_out_along_the_head_dim_as_the_dcpgroups_of(monkeypatch, dtype):
    xs = inputs_of(dtype)
    group, tp = groups_of(monkeypatch, xs)
    out = GATHER(group, xs[3], dim=1)
    ref = torch.cat(xs, dim=1)
    assert out.shape == (M, W * H, D) and out.dtype == dtype
    assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8))
    # at most the first eager call of the process is compared with the DCP group's own gather
    GATHER(group, xs[3], dim=1)
    assert tp.gather.calls == 2 and group.device_communicator.calls <= 1


def test_what_it_does_not_take_goes_back_to_vllm(monkeypatch):
    xs = inputs_of(torch.bfloat16)
    group, tp = groups_of(monkeypatch, xs)
    assert GATHER(group, xs[0], dim=0) is FallbackReason.OUT_OF_CONTRACT
    assert GATHER(group, xs[0][0, 0], dim=1) is FallbackReason.OUT_OF_CONTRACT
    other = types.SimpleNamespace(world_size=W, ranks=list(range(W)))
    assert GATHER(other, xs[0], dim=1) is FallbackReason.OUT_OF_CONTRACT
    odd = torch.zeros(M, H, D - 1, dtype=torch.float8_e4m3fn)
    assert GATHER(group, odd, dim=1) is FallbackReason.OUT_OF_CONTRACT
    assert GATHER(group, torch.zeros(M, 3, dtype=torch.int8), dim=1) is FallbackReason.OUT_OF_CONTRACT
    # the TP group's own call of all_gather, which the hook wraps too
    assert GATHER(tp, xs[0], dim=1) is FallbackReason.OUT_OF_CONTRACT
    assert tp.gather.calls == 0


@pytest.mark.parametrize("why", ["other ranks", "no aiter gather on the TP group"])
def test_a_tp_group_that_cannot_do_the_gather_faster_leaves_it_with_vllm(monkeypatch, why):
    xs = inputs_of(torch.bfloat16)
    group, tp = groups_of(monkeypatch, xs)
    if why == "other ranks":
        tp.ranks = list(range(W, 2 * W))
    else:
        tp.device_communicator.use_aiter_tp_all_gather = False
    assert GATHER(group, xs[0], dim=1) is FallbackReason.OUT_OF_CONTRACT
    assert tp.gather.calls == 0


def test_a_tp_gather_of_another_shape_goes_back_to_vllm(monkeypatch):
    """A gather that hands back its input's shape (an aiter that returns zeros in a capture's warm-up forward)."""
    xs = inputs_of(torch.bfloat16)
    group, tp = groups_of(monkeypatch, xs)
    tp.all_gather = lambda input_, dim: torch.zeros_like(input_)
    assert GATHER(group, xs[0], dim=1) is FallbackReason.OUT_OF_CONTRACT
    assert group.device_communicator.calls == 0


def test_a_capture_is_not_where_the_gathers_are_compared(monkeypatch):
    xs = inputs_of(torch.bfloat16)
    group, _ = groups_of(monkeypatch, xs, capturing=True)
    out = GATHER(group, xs[0], dim=1)
    assert torch.equal(out, torch.cat(xs, dim=1))
    assert group.device_communicator.calls == 0


BUILD = "vllm.v1.attention.backends.mla.rocm_aiter_mla.AiterMLAMetadataBuilder._build_decode"
(BUILD_DECODE,) = (declared.route for declared in hook.routes() if declared.callee == BUILD)


def expand(indices, lengths, first=0):
    """vLLM's _expand_page_indices_kernel, its write: request r's pages at its indptr range, page ids from ``first``."""
    at = 0
    for n in lengths:
        indices[at : at + n] = torch.arange(first, first + n, dtype=indices.dtype)
        at += n


@pytest.mark.parametrize(
    "bounds", [(64, 16, 40), (16, 64, 8), (1000, 3, 3)], ids=["shrinks", "grows", "past_end"]
)
def test_a_head_fill_leaves_the_buffer_as_a_whole_fill_does(bounds):
    """Step after step, the buffer after a head fill and the expansion equals the one after vLLM's whole fill: -1
    past the expanded pages, whatever the earlier steps wrote."""
    buffer = torch.zeros(256, dtype=torch.int32)
    ours, theirs = mla_page_indices.head_filled(buffer), torch.zeros(256, dtype=torch.int32)
    assert ours.data_ptr() == buffer.data_ptr() and ours.shape == buffer.shape
    for step, bound in enumerate(bounds):
        lengths = [min(bound, 256) // 2, min(bound, 256) - min(bound, 256) // 2]
        ours.bound = bound
        ours.fill_(-1)
        theirs.fill_(-1)
        expand(ours, lengths, first=step * 7)
        expand(theirs, lengths, first=step * 7)
        assert torch.equal(ours, theirs), step


def test_a_head_fill_sets_only_the_head_another_fill_the_whole_buffer():
    buffer = mla_page_indices.head_filled(torch.zeros(64, dtype=torch.int32))
    buffer.fill_(-1)  # the first: the whole buffer
    buffer[:] = 5
    buffer.bound = 8
    buffer.fill_(-1)  # the last bound was the whole buffer's
    buffer[:] = 5
    buffer.bound = 4
    buffer.fill_(-1)  # up to the last bound, 8
    assert torch.equal(buffer[:8], torch.full((8,), -1, dtype=torch.int32)) and int(buffer[8]) == 5
    buffer.fill_(3)
    assert torch.equal(buffer, torch.full((64,), 3, dtype=torch.int32))


def test_a_head_fill_after_another_fill_sets_the_whole_buffer_again():
    """A fill with another value leaves no entry at -1, so the next head fill is the whole buffer's whatever the
    bounds."""
    buffer = mla_page_indices.head_filled(torch.zeros(64, dtype=torch.int32))
    buffer.bound = 8
    buffer.fill_(-1)
    buffer.bound = 4
    buffer.fill_(-1)
    buffer.fill_(3)
    buffer.fill_(-1)
    assert torch.equal(buffer, torch.full((64,), -1, dtype=torch.int32))


def builder_of(model_type="kimi_k3", architectures=("KimiK3ForConditionalGeneration",), pages=4096):
    hf_config = types.SimpleNamespace(model_type=model_type, architectures=list(architectures))
    return types.SimpleNamespace(
        vllm_config=types.SimpleNamespace(model_config=types.SimpleNamespace(hf_config=hf_config)),
        paged_kv_indices=torch.zeros(pages, dtype=torch.int32),
    )


def build_args(n_reqs=3, max_seq_len=100):
    return (None, torch.zeros(n_reqs, dtype=torch.int32), max_seq_len, None, None, n_reqs * 5, 5, None)


@pytest.mark.parametrize(
    ("model_type", "architectures"),
    [("kimi_k3", ()), ("kimi_linear", ("KimiK3ForConditionalGeneration",))],
    ids=["model_type", "language_model_only"],
)
def test_a_kimi_k3_build_is_vllms_on_the_head_filled_buffer(monkeypatch, model_type, architectures):
    """vLLM's own build runs, its builder's buffer a view of the same storage and shape, bounded by the step's
    requests times (their longest sequence + 1024); the next step keeps that view."""
    seen = []

    def vllms_build(self, *args):
        seen.append((self.paged_kv_indices, self.paged_kv_indices.bound))
        return "metadata"

    monkeypatch.setattr(mla_page_indices, "original", lambda route: vllms_build)
    builder = builder_of(model_type, architectures)
    storage = builder.paged_kv_indices.data_ptr()
    assert BUILD_DECODE(builder, *build_args(3, 100)) == "metadata"
    assert BUILD_DECODE(builder, *build_args(2, 50)) == "metadata"
    (first, first_bound), (second, second_bound) = seen
    assert first is second and first.data_ptr() == storage and first.shape == (4096,)
    assert (first_bound, second_bound) == (3 * (100 + 1024), 2 * (50 + 1024))


def test_aklr_disable_leaves_a_kimi_k3_build_with_vllm(monkeypatch):
    monkeypatch.setenv("AKLR_DISABLE", mla_page_indices.ROUTE_ID)
    builder = builder_of()
    buffer = builder.paged_kv_indices
    assert BUILD_DECODE(builder, *build_args()) is FallbackReason.DISABLED
    assert builder.paged_kv_indices is buffer


def test_another_models_build_goes_back_to_vllm():
    builder = builder_of("deepseek_v4", ("DeepseekV4ForCausalLM",))
    buffer = builder.paged_kv_indices
    assert BUILD_DECODE(builder, *build_args()) is FallbackReason.OUT_OF_CONTRACT
    assert builder.paged_kv_indices is buffer


REDUCE = "vllm.v1.attention.ops.dcp.dcp_a2a_lse_reduce"
(MERGE,) = (declared.route for declared in hook.routes() if declared.callee == REDUCE)
assert MERGE.__module__ == dcp_combine.__name__
ROWS, HEADS = 10, 96


def merge_args(width=128, **changed):
    """A K3 decode step's merge as vLLM's dcp_a2a_v_up_proj_lse_reduce calls it: two requests of 5 rows, the LSE the
    first 96 heads' rows of the decode's buffer of 128, out this rank's 12 heads."""
    args = {
        "cp_attn_out": torch.zeros(ROWS, HEADS, width, dtype=torch.bfloat16),
        "cp_attn_lse": torch.zeros(ROWS, 128)[:, :HEADS],
        "cp_group": types.SimpleNamespace(
            world_size=W, ranks=list(range(W)), rank_in_group=0, cpu_group=None
        ),
        "seq_lens": torch.ones(2, dtype=torch.int32),
        "query_start_loc": torch.tensor([0, 5, 10], dtype=torch.int32),
        "out": torch.zeros(ROWS, HEADS // W, width, dtype=torch.bfloat16),
    }
    return {**args, **changed}


@pytest.fixture
def group_of_8(monkeypatch):
    """torch.distributed's default group as vLLM's TP8 sets it up, rank 0's, outside a graph capture; an object
    gather over the CPU group finds every rank's object as this rank's (the gathers it ran in ``gathered``). The
    route's widths start and end unset, as in a new process."""
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: W)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    gathered = []

    def all_gather_object(objects, obj, group=None):
        gathered.append(obj)
        objects[:] = [obj] * len(objects)

    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    dcp_combine.forget()
    yield gathered
    dcp_combine.forget()


@pytest.mark.parametrize(
    "changed",
    [
        {"return_lse": True},
        {"seq_lens": None, "query_start_loc": None},
        {"query_start_loc": torch.tensor([0, 10], dtype=torch.int32)},
        {"cp_attn_out": torch.zeros(ROWS, HEADS, 64, dtype=torch.bfloat16)},
        {"cp_attn_out": torch.zeros(ROWS, HEADS, 128, dtype=torch.float16)},
        {"cp_attn_lse": torch.zeros(ROWS, HEADS, dtype=torch.bfloat16)},
        {"out": torch.zeros(HEADS // W, ROWS, 128, dtype=torch.bfloat16).transpose(0, 1)},
        {"cp_group": types.SimpleNamespace(world_size=4, ranks=list(range(4)), rank_in_group=0)},
        {"cp_group": types.SimpleNamespace(world_size=W, ranks=list(range(W, 2 * W)), rank_in_group=0)},
    ],
    ids=[
        "lse_returned",
        "no_mask",
        "mask_bounds",
        "width",
        "dtype",
        "lse_dtype",
        "out_strided",
        "group",
        "ranks",
    ],
)
def test_a_merge_out_of_the_ops_contract_goes_back_to_vllm(group_of_8, changed):
    assert MERGE(**merge_args(**changed)) is FallbackReason.OUT_OF_CONTRACT


@pytest.mark.parametrize("width", [128, 512])
def test_in_a_graph_capture_a_head_width_no_eager_call_set_up_is_vllms(group_of_8, monkeypatch, width):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert MERGE(**merge_args(width)) is FallbackReason.NOT_WARMED


@pytest.mark.parametrize("width", [128, 512])
def test_a_head_width_the_op_serves_no_row_count_of_is_vllms_for_the_process(group_of_8, monkeypatch, width):
    """No GPU here: the dispatcher serves no row count, so the first eager call (one gather of the ranks' hosts and
    row counts) leaves the width vLLM's, and later calls, a capture's too, take that verdict without asking again."""
    assert MERGE(**merge_args(width)) is FallbackReason.NO_WORKLOAD
    assert MERGE(**merge_args(width)) is FallbackReason.NO_WORKLOAD
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert MERGE(**merge_args(width)) is FallbackReason.NO_WORKLOAD
    assert len(group_of_8) == 1


def test_a_group_on_more_than_one_host_leaves_the_width_vllms(group_of_8, monkeypatch):
    """The kernel opens its peers' memory over HIP IPC: ranks on two hosts leave the width vLLM's at its set-up."""

    def two_hosts(objects, obj, group=None):
        objects[:] = [(f"host{r // 4}", *obj[1:]) for r in range(len(objects))]

    monkeypatch.setattr(torch.distributed, "all_gather_object", two_hosts)
    args = merge_args(is_lse_base_on_e=False)
    assert MERGE(**args) is FallbackReason.OUT_OF_CONTRACT
    assert MERGE(**args) is FallbackReason.OUT_OF_CONTRACT


def test_a_device_of_fewer_cus_than_the_launchs_workgroups_leaves_the_width_vllms(group_of_8, monkeypatch):
    """The launch's workgroups poll each other's puts, so all of them must be resident at once: a device of fewer
    CUs (a partitioned GPU) leaves the width vLLM's at its set-up, before any launch."""
    monkeypatch.setattr(dcp_combine.kimi_k3_vllm_dcp_combine, "fallback_reason", lambda **call: None)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: types.SimpleNamespace(multi_processor_count=32)
    )
    assert MERGE(**merge_args()) is FallbackReason.OUT_OF_CONTRACT
    assert MERGE(**merge_args()) is FallbackReason.OUT_OF_CONTRACT
    assert len(group_of_8) == 1


def test_a_micro_batched_step_is_vllms(group_of_8, monkeypatch):
    """A step run as micro-batches (dual-batch overlap) may have two merges in flight at once: vLLM's."""
    context = types.SimpleNamespace(ubatch_slices=[slice(0, 5), slice(5, 10)])
    forward_context = types.ModuleType("vllm.forward_context")
    forward_context.is_forward_context_available = lambda: True
    forward_context.get_forward_context = lambda: context
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.forward_context", forward_context)
    assert MERGE(**merge_args()) is FallbackReason.OUT_OF_CONTRACT
    assert not group_of_8


def test_the_indexers_candidates_go_to_the_tp_groups_gather_as_their_bytes(monkeypatch):
    """The DSA indexer's merge of every rank's top-k candidates (Kimi-K3.1 on vLLM 0.35's ROCm path): a 2-D int64
    [rows, topk] gathered along its last dim. The TP group's gather takes it as bf16 words of the same bytes and
    lays every rank's candidates out as the DCP group's own all_gather(dim=1) does."""
    torch.manual_seed(1)
    xs = [torch.randint(-(2**62), 2**62, (M, 2048), dtype=torch.int64) for _ in range(W)]
    group, tp = groups_of(monkeypatch, xs)
    out = GATHER(group, xs[5], dim=1)
    assert out.dtype == torch.int64 and out.shape == (M, W * 2048)
    assert torch.equal(out, torch.cat(xs, dim=1)) and tp.gather.calls == 1


class AiterGather:
    """aiter's custom all-gather as vLLM's TP communicator holds it (``aiter_ar_comm``, vLLM's wrapper of aiter's
    CustomAllreduce): it takes a rank's input up to ``cap`` bytes; aiter's own (``aiter_ca``) unregistered gather
    along the last dim writes every rank's rows into the output it is handed, rank-major within a row (vLLM's
    wrapper of that gather takes no output). ``calls``: (first row, rows, the output's storage) of each gather."""

    def __init__(self, ranks_inputs, me, cap):
        self.rows = [x.contiguous().view(torch.bfloat16).view(x.shape[0], -1) for x in ranks_inputs]
        self.base, self.cap, self.calls = ranks_inputs[me].data_ptr(), cap, []
        self.aiter_ca = types.SimpleNamespace(all_gather_unreg=self.aiters_gather)

    def should_custom_ag(self, inp):
        return inp.numel() * inp.element_size() <= self.cap

    def all_gather_unreg(self, inp, dim=0):
        raise AssertionError("vLLM's wrapper of the gather allocates its own output")

    def aiters_gather(self, inp, out=None, dim=0):
        assert dim == -1 and self.should_custom_ag(inp) and out is not None
        first = (inp.data_ptr() - self.base) // (inp.shape[1] * inp.element_size())
        out.copy_(torch.cat([r[first : first + inp.shape[0]] for r in self.rows], dim=1))
        self.calls.append((first, inp.shape[0], out.untyped_storage().data_ptr()))
        return out


def test_a_gather_past_aiters_size_goes_in_row_chunks_straight_into_its_output(monkeypatch):
    """A prefill step's query (each rank's [tokens, 12, 576] bf16, ~90 MB at 6K tokens) is past what aiter's custom
    all-gather takes at once, so vLLM's TP gather would run it on RCCL along dim 0 and copy the result into the head
    order. Outside a capture the route gathers it in chunks of rows aiter takes, each written by aiter's last-dim
    gather into its rows of one output: the DCP group's layout, no reordering copy, vLLM's gather not called."""
    xs = inputs_of(torch.bfloat16)
    group, tp = groups_of(monkeypatch, xs)
    aiter = AiterGather(xs, me=3, cap=3 * H * D * 2)
    tp.device_communicator.aiter_ar_comm = aiter
    out = GATHER(group, xs[3], dim=1)
    assert torch.equal(out, torch.cat(xs, dim=1)) and tp.gather.calls == 0
    firsts = [first for first, _, _ in aiter.calls]
    assert firsts == sorted(firsts) and sum(rows for _, rows, _ in aiter.calls) == M
    assert {storage for _, _, storage in aiter.calls} == {out.untyped_storage().data_ptr()}


def test_a_gather_past_aiters_size_of_rows_not_whole_16_byte_packs_stays_the_tp_groups(monkeypatch):
    """AITER's last-dim gather counts a row in 16-byte packs, rounding down: rows of 24 bytes (bf16 [rows, 12]) are
    not gathered in chunks, the TP group's own gather takes them."""
    torch.manual_seed(2)
    xs = [torch.randn(M, 12).to(torch.bfloat16) for _ in range(W)]
    group, tp = groups_of(monkeypatch, xs)
    aiter = AiterGather(xs, me=1, cap=2 * 12 * 2)
    tp.device_communicator.aiter_ar_comm = aiter
    assert torch.equal(GATHER(group, xs[1], dim=1), torch.cat(xs, dim=1))
    assert tp.gather.calls == 1 and aiter.calls == []


def test_inside_a_capture_a_gather_past_aiters_size_stays_the_tp_groups(monkeypatch):
    xs = inputs_of(torch.bfloat16)
    group, tp = groups_of(monkeypatch, xs, capturing=True)
    aiter = AiterGather(xs, me=0, cap=3 * H * D * 2)
    tp.device_communicator.aiter_ar_comm = aiter
    assert torch.equal(GATHER(group, xs[0], dim=1), torch.cat(xs, dim=1))
    assert tp.gather.calls == 1 and aiter.calls == []
