# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's KDA prefill on vLLM (kda.py's chunk_kda_prefill) to AKLR's kimi_k3_kda_prefill and its snapshot op:
what the route takes, how it hands vLLM's paged state over, which calls go back to vLLM, and what validation draws
for the snapshot workloads."""

import inspect
import itertools
import json

import pytest
import torch

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.kimi_k3.kda_prefill import api as kda_api
from tests.op_case import OpCase

CALLEE = "vllm.models.kimi_k3.amd.kda.chunk_kda_prefill"
(CHUNK_KDA_PREFILL,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)

HEADS, DIM, SLOTS, CONV = 2, 128, 3, 96
# the route remembers the table's answer for a call's shapes and gate bound: every call here has a bound of its own
BOUNDS = itertools.count(5)

# vLLM 0.34.0's and 0.32.1rc1.dev276's models/kimi_k3/amd/ops/kda_prefill.py
VLLM_PARAMETERS = (
    "q k v raw_g raw_beta A_log g_bias scale initial_state output_final_state lower_bound "
    "use_qk_l2norm_in_kernel cu_seqlens chunk_indices chunk_offsets backend out checkpoint_state "
    "checkpoint_offsets checkpoint_state_indices state_cache state_indices has_initial_state"
).split()


def test_the_route_takes_vllms_parameters():
    assert list(inspect.signature(CHUNK_KDA_PREFILL).parameters) == VLLM_PARAMETERS


def vllm_call(direct_out, seqlens=(5, 3), conv=CONV):
    """A fused-backend call as kda.py makes it: [1, T, H, D] views, beta a column slice of the
    fused projection, the recurrent state in pages shared with the convolution state (``conv``
    columns of it a page)."""
    gen = torch.Generator().manual_seed(0)
    tokens = sum(seqlens)

    def randn(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen) * scale).to(torch.bfloat16)

    projection = randn(tokens, HEADS * DIM + HEADS)
    pages = torch.randn(SLOTS, HEADS * DIM * DIM + conv, generator=gen)
    out = torch.empty(1, tokens + 2, HEADS, DIM, dtype=torch.bfloat16)
    return dict(
        q=randn(1, tokens, HEADS, DIM),
        k=randn(1, tokens, HEADS, DIM),
        v=randn(1, tokens, HEADS, DIM),
        raw_g=randn(1, tokens, HEADS, DIM, scale=DIM**-0.5),
        raw_beta=projection[:, HEADS * DIM :].unsqueeze(0),
        A_log=torch.rand(HEADS, generator=gen).add(1).log(),
        g_bias=torch.randn(HEADS * DIM, generator=gen),
        lower_bound=-float(next(BOUNDS)),
        state_cache=pages[:, : HEADS * DIM * DIM].view(SLOTS, HEADS, DIM, DIM),
        state_indices=torch.tensor([2, 0], dtype=torch.int32),
        has_initial_state=torch.tensor([True, False]),
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=torch.tensor([0, seqlens[0], tokens], dtype=torch.int32),
        backend="fused",
        out=out[:, 2:] if direct_out else None,
    ), pages


class Op:
    """An op as the route sees it: dispatch's question first (``reason``: None when it serves), then the call, which
    returns the out rows it was handed, else rows of its own."""

    def __init__(self, reason=None):
        self.reason, self.asked, self.calls = reason, 0, []

    def fallback_reason(self, *args, **kwargs):
        self.asked += 1
        return self.reason

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        out = kwargs["out"]
        return out if out is not None else torch.zeros(args[0].shape, dtype=torch.bfloat16)


def unasked(*args, **kwargs):
    pytest.fail("the op ran")


@pytest.mark.parametrize("direct_out", [True, False], ids=["into_out", "own_out"])
def test_a_fused_call_hands_vllms_paged_state_over(monkeypatch, direct_out):
    op = Op()
    monkeypatch.setattr(kda_api, "kimi_k3_kda_prefill", op)
    call, pages = vllm_call(direct_out)
    out, final_state = CHUNK_KDA_PREFILL(**call)
    assert final_state is None and out.shape == (1, 8, HEADS, DIM)
    if direct_out:
        assert out.data_ptr() == call["out"].data_ptr()
    ((args, kwargs),) = op.calls
    q, k, v, raw_g, raw_beta, a_log, g_bias, state_cache, state_indices, has_initial_state, cu_seqlens = args
    for handed, name in ((q, "q"), (k, "k"), (v, "v"), (raw_g, "raw_g")):
        assert handed.shape == (8, HEADS, DIM) and handed.data_ptr() == call[name].data_ptr()
    # beta, a column slice of the fused projection, is copied dense to be served
    assert raw_beta.is_contiguous() and torch.equal(raw_beta, call["raw_beta"][0])
    assert a_log is call["A_log"] and g_bias.shape == (HEADS, DIM)
    assert state_cache.shape == (SLOTS, HEADS * DIM, DIM) and state_cache.data_ptr() == pages.data_ptr()
    assert state_indices is call["state_indices"] and has_initial_state is call["has_initial_state"]
    assert cu_seqlens is call["cu_seqlens"]
    assert kwargs == {
        "state_storage": "strided_rows",
        "scale": DIM**-0.5,
        "lower_bound": call["lower_bound"],
        "out": None if call["out"] is None else kwargs["out"],
    }
    assert direct_out == (kwargs["out"] is not None)


@pytest.mark.parametrize(
    "change",
    [
        {"backend": "triton"},
        {"backend": "gluon"},
        {"use_qk_l2norm_in_kernel": False},
        {"state_cache": None, "initial_state": torch.zeros(2, HEADS, DIM, DIM)},
        {"output_final_state": True},
        {"g_bias": None},
    ],
    ids=[
        "triton",
        "gluon",
        "no_l2norm",
        "no_cache",
        "final_state",
        "no_bias",
    ],
)
def test_other_calls_stay_with_vllm(monkeypatch, change):
    monkeypatch.setattr(kda_api, "kimi_k3_kda_prefill", unasked)
    call, _ = vllm_call(direct_out=True)
    call.update(change)
    assert CHUNK_KDA_PREFILL(**call) is FallbackReason.OUT_OF_CONTRACT


def test_a_state_not_dense_per_slot_stays_with_vllm(monkeypatch):
    monkeypatch.setattr(kda_api, "kimi_k3_kda_prefill", unasked)
    call, _ = vllm_call(direct_out=True)
    call["state_cache"] = torch.zeros(SLOTS, DIM, HEADS, DIM).transpose(1, 2)
    assert CHUNK_KDA_PREFILL(**call) is FallbackReason.OUT_OF_CONTRACT


def test_a_declined_op_call_goes_back_to_vllm(monkeypatch):
    op = Op(FallbackReason.NO_WORKLOAD)
    monkeypatch.setattr(kda_api, "kimi_k3_kda_prefill", op)
    call, _ = vllm_call(direct_out=True)
    assert CHUNK_KDA_PREFILL(**call) is FallbackReason.NO_WORKLOAD
    assert op.asked == 1 and not op.calls


def test_a_declined_shape_is_not_asked_again(monkeypatch):
    op = Op(FallbackReason.NO_WORKLOAD)
    monkeypatch.setattr(kda_api, "kimi_k3_kda_prefill", op)
    call, _ = vllm_call(direct_out=True)
    for _ in range(3):
        assert CHUNK_KDA_PREFILL(**call) is FallbackReason.NO_WORKLOAD
    assert op.asked == 1 and not op.calls


def test_a_shape_served_last_time_skips_the_question_until_dispatch_declines_it(monkeypatch):
    answers = [None, None, FallbackReason.NO_WORKLOAD, None]

    class Dispatch(Op):
        def __call__(self, *args, **kwargs):  # dispatch: asks again, serves or declines
            reason = answers.pop(0)
            assert args[4].is_contiguous()  # beta, copied to be served
            return reason if reason is not None else kwargs["out"]

    op = Dispatch()
    monkeypatch.setattr(kda_api, "kimi_k3_kda_prefill", op)
    call, _ = vllm_call(direct_out=True)
    assert CHUNK_KDA_PREFILL(**call)[0] is call["out"] and op.asked == 1
    assert CHUNK_KDA_PREFILL(**call)[0] is call["out"] and op.asked == 1  # served: not asked
    assert CHUNK_KDA_PREFILL(**call) is FallbackReason.NO_WORKLOAD and op.asked == 1
    # declined since: asked again
    assert CHUNK_KDA_PREFILL(**call)[0] is call["out"] and op.asked == 2


def test_while_exporting_every_call_is_asked_and_once_it_is_over_the_answers_are_kept_again(monkeypatch):
    """An export counts every call dispatch sees, so while exporting the route keeps no answer of the table; it reads
    AKLR_EXPORT as ``env`` has it, so once the export is over (``env`` reading it again) it keeps them again."""
    op = Op(FallbackReason.NO_WORKLOAD)
    monkeypatch.setattr(kda_api, "kimi_k3_kda_prefill", op)
    call, _ = vllm_call(direct_out=True)
    monkeypatch.setenv("AKLR_EXPORT", "1")
    env.reset_cache("AKLR_EXPORT")
    for _ in range(2):
        assert CHUNK_KDA_PREFILL(**call) is FallbackReason.NO_WORKLOAD
    assert op.asked == 2
    monkeypatch.delenv("AKLR_EXPORT")
    env.reset_cache("AKLR_EXPORT")
    for _ in range(2):
        assert CHUNK_KDA_PREFILL(**call) is FallbackReason.NO_WORKLOAD
    assert op.asked == 3 and not op.calls


# vLLM's mid-prefill snapshot: kda.py passes the paged cache itself as checkpoint_state, each sequence's offset into its
# query (a multiple of 64, 0 for none) and the cache row to write it to (NULL_BLOCK_ID for none)
CK_SLOTS, NULL = 5, 0


def checkpoint_call(offsets, rows, seqlens=(5, 3), conv=CONV):
    call, _ = vllm_call(direct_out=True, seqlens=seqlens)
    gen = torch.Generator().manual_seed(1)
    pages = torch.randn(CK_SLOTS, HEADS * DIM * DIM + conv, generator=gen)
    cache = pages[:, : HEADS * DIM * DIM].view(CK_SLOTS, HEADS, DIM, DIM)
    call.update(
        state_cache=cache,
        state_indices=torch.tensor([2, 3], dtype=torch.int32),
        checkpoint_state=cache,
        checkpoint_offsets=torch.tensor(offsets, dtype=torch.int32),
        checkpoint_state_indices=torch.tensor(rows, dtype=torch.int32),
    )
    return call, pages


class SnapshotOp(Op):
    """The snapshot op: writes sequence s's staging row full of s + 1, whichever chunk it was asked for."""

    def __call__(self, *args, **kwargs):
        staging = args[12]
        for s in range(staging.shape[0]):
            staging[s] = s + 1
        return super().__call__(*args, **kwargs)


@pytest.mark.parametrize(
    ("offsets", "rows", "chunks", "taken"),
    [
        ([64, 0], [1, NULL], [1, 0], {1: 1}),
        ([0, 64], [NULL, 4], [0, 1], {4: 2}),
        ([64, 64], [1, 4], [1, 1], {1: 1, 4: 2}),
        ([64, 0], [NULL, NULL], [0, 0], {}),
        ([3, 0], [1, NULL], [0, 0], {}),
        ([0, 0], [NULL, NULL], [0, 0], {}),
    ],
    ids=["first", "second", "both", "no_row", "not_a_chunk", "none"],
)
def test_a_call_with_snapshots_takes_them_into_the_cache_rows(monkeypatch, offsets, rows, chunks, taken):
    """vLLM's offsets reach the op in 64-token chunks, 0 where none is taken (not a whole chunk, or the null block for
    its row); each snapshot taken lands in its cache row, and no other row is written."""
    op = SnapshotOp()
    monkeypatch.setattr(kda_api, "kimi_k3_kda_prefill_checkpoint", op)
    monkeypatch.setattr(kda_api, "kimi_k3_kda_prefill", unasked)
    call, pages = checkpoint_call(offsets, rows, seqlens=(70, 66))
    before = pages.clone()
    out, final_state = CHUNK_KDA_PREFILL(**call)
    assert final_state is None and out.data_ptr() == call["out"].data_ptr()
    ((args, _),) = op.calls
    assert args[11].tolist() == chunks and args[11].dtype == torch.int32
    assert args[12].shape == (2, HEADS * DIM, DIM) and args[12].dtype == torch.float32
    states = HEADS * DIM * DIM
    for row in range(CK_SLOTS):
        if row in taken:
            assert bool((pages[row, :states] == taken[row]).all())
        else:
            assert torch.equal(pages[row, :states], before[row, :states])
    assert torch.equal(pages[:, states:], before[:, states:])  # the convolution state


def test_a_partial_checkpoint_stays_with_vllm(monkeypatch):
    monkeypatch.setattr(kda_api, "kimi_k3_kda_prefill_checkpoint", unasked)
    call, _ = checkpoint_call([64, 0], [1, NULL])
    call["checkpoint_state_indices"] = None
    assert CHUNK_KDA_PREFILL(**call) is FallbackReason.OUT_OF_CONTRACT


def test_a_drawn_snapshot_point_is_inside_its_sequence():
    """What validation draws for a committed snapshot workload of several sequences is in the contract: every
    sequence at least n_tokens // n_seqs long, each snapshot point short of that."""
    contract = OpCase.of("kimi_k3_kda_prefill_checkpoint@1.0").contract
    several = 0
    for path in committed_schema_paths(op_dir(contract.op_package)):
        data = json.loads(path.read_text())
        if data["contract_id"] != contract.contract_id:
            continue
        for workload in data["workloads"]:
            if workload["axes"]["n_seqs"] == 1:
                continue
            several += 1
            case = OpCase(contract.point_from_json(data, workload["axes"]))
            for i in range(8):
                inputs = case.inputs(f"numeric/{i}")
                lengths = inputs["cu_seqlens"].diff()
                assert int(lengths.min()) >= workload["axes"]["n_tokens"] // workload["axes"]["n_seqs"]
                assert bool((inputs["checkpoint_chunks"].long() * 64 < lengths).all())
    assert several


# the route warms an op's committed workloads once a layer shape (its state pages' pitch among it): every test of the
# warm-up has state pages of a pitch of its own
CONVS = itertools.count(CONV + 1)


def committed(monkeypatch, tmp_path, contract, workloads, heads=HEADS):
    """The op's committed schemas, as the route reads them: one of ``heads`` heads of DIM, its workloads (n_tokens,
    n_seqs)."""
    path = tmp_path / "schema.json"
    path.write_text(
        json.dumps(
            {
                "contract_id": contract.contract_id,
                "axes": {
                    "n_heads": {"type": "const", "value": heads},
                    "head_dim": {"type": "const", "value": DIM},
                },
                "workloads": [{"axes": {"n_tokens": n, "n_seqs": s}} for n, s in workloads],
            }
        )
    )
    monkeypatch.setattr(kda_api, "committed_schema_paths", lambda directory: [path])


def test_the_first_call_runs_each_committed_workload_of_its_rows_once_on_rows_of_its_own(
    monkeypatch, tmp_path
):
    """A layer's first call runs the op once on each committed workload of at most its rows, before its own call, on
    rows of its own: dense rows of the workload's tokens, its sequences in equal parts, state pages of the layer's
    pitch but not the layer's. So the kernels' first launch of each committed shape, which compiles it, comes with
    the layer's first prefill call (on vLLM 0.35.0 the eager run before its largest graph capture), not with the
    first request of that shape. Later calls warm nothing."""
    from aklr.plugins.vllm.models.kimi_k3.kda_prefill.contract import KIMI_K3_KDA_PREFILL

    committed(monkeypatch, tmp_path, KIMI_K3_KDA_PREFILL, [(4, 1), (6, 2), (64, 1)])
    warmed = [(4, 1), (6, 2)]
    op = Op()
    monkeypatch.setattr(kda_api, "kimi_k3_kda_prefill", op)
    call, pages = vllm_call(direct_out=True, conv=next(CONVS))
    CHUNK_KDA_PREFILL(**call)
    *warm, own = op.calls
    assert [(args[0].shape[0], args[8].shape[0]) for args, _ in warm] == warmed
    for (args, kwargs), (n, seqs) in zip(warm, warmed, strict=True):
        q, k, v, raw_g, raw_beta, _, _, state_cache, state_indices, has_initial_state, cu_seqlens = args
        assert all(t.shape == (n, HEADS, DIM) and t.is_contiguous() for t in (q, k, v, raw_g))
        assert raw_beta.shape == (n, HEADS) and raw_beta.is_contiguous()
        assert state_cache.shape == (seqs, HEADS * DIM, DIM)
        assert state_cache.stride(0) == pages.stride(0) and state_cache.data_ptr() != pages.data_ptr()
        assert state_indices.tolist() == list(range(seqs)) and not has_initial_state.any()
        assert cu_seqlens[0] == 0 and cu_seqlens[-1] == n and len(cu_seqlens) == seqs + 1
        assert kwargs["lower_bound"] == call["lower_bound"] and kwargs["out"] is None
    assert own[0][0].data_ptr() == call["q"].data_ptr()
    CHUNK_KDA_PREFILL(**call)
    assert len(op.calls) == len(warm) + 2


def test_a_call_of_more_rows_warms_the_workloads_between(monkeypatch, tmp_path):
    """A layer whose first call was short (no graph captured before the first request, so no eager run at the token
    budget): a later call of more rows warms the committed workloads past the rows warmed so far, up to its own."""
    from aklr.plugins.vllm.models.kimi_k3.kda_prefill.contract import KIMI_K3_KDA_PREFILL

    committed(monkeypatch, tmp_path, KIMI_K3_KDA_PREFILL, [(4, 1), (64, 1), (512, 1)])
    op = Op()
    monkeypatch.setattr(kda_api, "kimi_k3_kda_prefill", op)
    conv = next(CONVS)
    CHUNK_KDA_PREFILL(**vllm_call(direct_out=True, conv=conv)[0])
    CHUNK_KDA_PREFILL(**vllm_call(direct_out=True, seqlens=(40, 30), conv=conv)[0])
    assert [args[0].shape[0] for args, _ in op.calls] == [4, 8, 64, 70]


def test_while_exporting_nothing_is_warmed(monkeypatch, tmp_path):
    """An export records every call dispatch sees: the warm-up's would be calls the model never made."""
    from aklr.plugins.vllm.models.kimi_k3.kda_prefill.contract import KIMI_K3_KDA_PREFILL

    monkeypatch.setenv("AKLR_EXPORT", "1")
    env.reset_cache("AKLR_EXPORT")
    committed(monkeypatch, tmp_path, KIMI_K3_KDA_PREFILL, [(4, 1)])
    op = Op()
    monkeypatch.setattr(kda_api, "kimi_k3_kda_prefill", op)
    CHUNK_KDA_PREFILL(**vllm_call(direct_out=True, conv=next(CONVS))[0])
    assert [args[0].shape[0] for args, _ in op.calls] == [8]


def test_the_snapshot_op_warms_its_own_workloads_with_no_snapshot_taken(monkeypatch, tmp_path):
    """A call with snapshots warms the snapshot op's committed workloads: each with its chunks all 0 (no snapshot
    taken) and staging rows of its own."""
    from aklr.plugins.vllm.models.kimi_k3.kda_prefill.contract import KIMI_K3_KDA_PREFILL_CHECKPOINT

    committed(monkeypatch, tmp_path, KIMI_K3_KDA_PREFILL_CHECKPOINT, [(64, 1), (128, 2), (4096, 1)])
    op = SnapshotOp()
    monkeypatch.setattr(kda_api, "kimi_k3_kda_prefill_checkpoint", op)
    monkeypatch.setattr(kda_api, "kimi_k3_kda_prefill", unasked)
    call, _ = checkpoint_call([64, 0], [1, NULL], seqlens=(70, 66), conv=next(CONVS))
    CHUNK_KDA_PREFILL(**call)
    *warm, own = op.calls
    rows = (HEADS * DIM, DIM)
    assert [(args[0].shape[0], args[11].tolist(), tuple(args[12].shape)) for args, _ in warm] == [
        (64, [0], (1, *rows)),
        (128, [0, 0], (2, *rows)),
    ]
    assert all(args[11].dtype == torch.int32 and args[12].dtype == torch.float32 for args, _ in warm)
    assert own[0][0].data_ptr() == call["q"].data_ptr()
