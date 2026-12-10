# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the model routes leave to sglang before asking an op, on stand-ins of sglang 0.5.23 (and of 0.5.22's forward
context, for a route that declares both). And Kimi-K3.1's MoE tail gathered into the next attention read (sglang
0.5.24): the tails the op takes, the one verdict the TP ranks agree on, and the sizes it serves keyed to its schemas."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.core.contract.registry import ContractRegistry
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.attn_residual_gather import api as tail_gather
from aklr.plugins.sglang.layers.attn_residual_gather.contract import KIMI_K3_TAIL_GATHER_ATTN_RES
from aklr.plugins.sglang.models.deepseek_v2 import api as deepseek_v2
from aklr.plugins.sglang.models.qwen2_moe import api as qwen2_moe
from aklr.plugins.sglang.models.qwen3_5 import api as qwen3_5
from aklr.plugins.sglang.models.qwen3_moe import api as qwen3_moe
from aklr.plugins.sglang.models.qwen3_next import api as qwen3_next

ROUTES = {declared.target: declared.route for declared in hook.routes()}
DEEPSEEK_V2_MOE = ROUTES["sglang.srt.models.deepseek_v2.DeepseekV2MoE.forward_normal"]
QWEN2_ROUTER_EXPERTS = ROUTES["sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock._forward_router_experts"]
QWEN3_MOE = ROUTES["sglang.srt.models.qwen3_moe.Qwen3MoeSparseMoeBlock.forward_normal"]
GDN = {
    qwen3_5: ROUTES["sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward"],
    qwen3_next: ROUTES["sglang.srt.models.qwen3_next.Qwen3GatedDeltaNet.forward"],
}


@pytest.fixture
def moe_checks(monkeypatch):
    """The checks after DeepSeek-V2's own, recorded when reached, which send the call back to sglang."""
    reached = []
    monkeypatch.setattr(deepseek_v2.moe_blocks, "runtime_falls_back", lambda: reached.append(True) or True)
    for op in ("deepseek_v2_mxfp4_moe", "deepseek_v2_fp8_moe"):
        monkeypatch.setattr(deepseek_v2, op, lambda **_: pytest.fail("an op was asked"))
    return reached


def padding_bound(bound):
    """sglang 0.5.23's forward context, its MoE padding bound ``bound``."""
    return SimpleNamespace(moe_num_token_non_padded=lambda: bound)


def forward_context(monkeypatch, context):
    """sglang's forward context module, ``context`` the active context."""
    module = ModuleType("sglang.srt.model_executor.forward_context")
    module.has_forward_context = lambda: True
    module.get_forward_context = lambda: context
    monkeypatch.setitem(sys.modules, module.__name__, module)


@pytest.mark.parametrize(
    ("bound", "masked"), [(None, False), (torch.tensor([3]), True)], ids=["no_padding", "padded_rows"]
)
def test_a_deepseek_v2_moe_whose_padded_rows_sglang_masks_stays_on_sglang(
    monkeypatch, moe_checks, bound, masked
):
    """sglang 0.5.23's top-k masks padded rows by the forward context's bound, no longer an argument."""
    forward_context(monkeypatch, padding_bound(bound))
    assert DEEPSEEK_V2_MOE(SimpleNamespace(), torch.zeros(4, 8)) is FallbackReason.OUT_OF_CONTRACT
    assert moe_checks == ([] if masked else [True])


def test_a_deepseek_v2_moe_whose_output_sum_is_left_stays_on_sglang(moe_checks):
    """sglang 0.5.23's leave_output_sum: a later step sums the experts' output, the op's sum."""
    assert (
        DEEPSEEK_V2_MOE(SimpleNamespace(), torch.zeros(4, 8), leave_output_sum=True)
        is FallbackReason.OUT_OF_CONTRACT
    )
    assert moe_checks == []


@pytest.mark.parametrize(
    ("context", "masked"),
    [
        (padding_bound(None), False),
        (padding_bound(torch.tensor([3])), True),
        # 0.5.22's ForwardContext holds only the attention backend, and its top-k masks no rows
        (SimpleNamespace(attn_backend=None), False),
    ],
    ids=["no_padding", "padded_rows", "sglang_0_5_22"],
)
def test_a_qwen3_moe_whose_padded_rows_sglang_masks_stays_on_sglang(monkeypatch, context, masked):
    """sglang 0.5.23's top-k masks padded rows by the forward context's bound, a bound 0.5.22's
    Qwen3-MoE forward_normal never passed it."""
    reached = []
    monkeypatch.setattr(qwen3_moe.moe_blocks, "runtime_falls_back", lambda: reached.append(True) or True)
    monkeypatch.setattr(qwen3_moe, "qwen3_moe_fp8_moe", lambda **_: pytest.fail("an op was asked"))
    forward_context(monkeypatch, context)
    assert QWEN3_MOE(SimpleNamespace(), torch.zeros(4, 8)) is FallbackReason.OUT_OF_CONTRACT
    assert reached == ([] if masked else [True])


@pytest.mark.parametrize("api", [qwen3_5, qwen3_next], ids=["qwen3_5", "qwen3_next"])
def test_a_dp_relabeled_decode_stays_on_sglang(api):
    """sglang 0.5.23 relabels a decode batch a one-token extend under DP attention."""
    batch = SimpleNamespace(forward_mode="extend", logical_forward_mode="decode")
    assert GDN[api](SimpleNamespace(), torch.zeros(4, 8), batch) is FallbackReason.OUT_OF_CONTRACT


@pytest.mark.parametrize(
    ("loaded", "pad"), [({}, 0), ({"intermediate_pad": None}, 0), ({"intermediate_pad": 128}, 128)]
)
def test_mxfp4_router_experts_take_the_padding_sglangs_loader_added(monkeypatch, loaded, pad):
    """sglang 0.5.23's Quark MXFP4 loader pads the experts' intermediate size to aiter's alignment
    and keeps the pad on the experts, for aiter to skip; experts loaded without one have none."""
    module = ModuleType("sglang.srt.runtime_context")
    module.get_parallel = lambda: SimpleNamespace(moe_ep_size=1)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    for check in ("runtime_falls_back", "topk_falls_back", "experts_fall_back"):
        monkeypatch.setattr(qwen2_moe.moe_blocks, check, lambda *args, **kwargs: False)
    calls = []
    monkeypatch.setattr(qwen2_moe, "qwen2_moe_mxfp4_router_experts", lambda **call: calls.append(call))
    weight = torch.zeros(1)
    experts = SimpleNamespace(
        scheme=type("QuarkW4A4MXFp4MoE", (), {})(),
        w13_weight=weight,
        w13_weight_scale=weight,
        w2_weight=weight,
        w2_weight_scale=weight,
        **loaded,
    )
    block = SimpleNamespace(
        experts=experts,
        topk=SimpleNamespace(topk_config=SimpleNamespace(top_k=10)),
        gate=SimpleNamespace(weight=weight),
        shared_expert_gate=SimpleNamespace(weight=weight),
        num_fused_shared_experts=1,
    )
    QWEN2_ROUTER_EXPERTS(block, torch.zeros(4, 8))
    (call,) = calls
    assert call["intermediate_pad"] == pad and call["topk"] == 10


# ------------------------- kimi_k3_tail_gather_attn_res: Kimi-K3.1's MoE tail gathered into the next attention read

BF16 = torch.bfloat16


class OnGpu(torch.Tensor):
    """A CPU tensor the routes take for a GPU's."""

    is_cuda = True


TAIL_READ = ROUTES["sglang.srt.layers.attn_residual_hip.gather_tail_read"]
TAIL_CODEC = FastKeyCodec.from_contract(KIMI_K3_TAIL_GATHER_ATTN_RES)
TAIL_KEY = FastKeyFnGenerator(TAIL_CODEC, None).generate()
TAIL_PARAMS = ("part", "shared", "prefix", "bank", "score_weight", "norm_weight")
TAIL_TP, TAIL_HIDDEN, BANK_ROWS, TAIL_RANK = 8, 7168, 8, 3
# the projected tail's rows a decode step serves: c16 at 70 and 80 rows, c48 at 90 to 110 and 200 and 240
SERVED_TAIL_ROWS = (70, 80, 90, 100, 110, 200, 240)
# every bank state of the model's blocks: 1 to 8 rows read, the stream written as the next one below 8
BANK_STATES = [(n, False) for n in range(1, BANK_ROWS + 1)] + [(n, True) for n in range(1, BANK_ROWS)]


def committed_tail_keys():
    """The keys the op's committed schemas serve, as the dispatcher matches them."""
    schemas, errors = ContractRegistry.default().read_schemas(tail_gather.__name__.rpartition(".")[0])
    assert errors == []
    return {
        TAIL_CODEC.match_key(TAIL_CODEC.to_fast_key(s.point(w.axes))) for _, s in schemas for w in s.workloads
    }


def tail_key(args, kwargs):
    """The contract's own key of the call the route made."""
    return TAIL_KEY(dict(zip(TAIL_PARAMS, args, strict=True)) | kwargs | {"normalized": None, "stream": None})


class TailGatherOp:
    """The op on this rank: what its dispatcher answers (``reason``, or ``keys``: served where the call's key is one
    of them, else no_workload; else a kernel of the package tests_tail_gather_kernel) and what a call returns
    (``result``, else outputs the caller can tell), and the calls it is asked and made."""

    def __init__(self):
        self.reason, self.keys, self.result = None, None, None
        self.asked, self.calls, self.outputs = [], [], []

    def serving(self, *args, **kwargs):
        self.asked.append((args, kwargs))
        if self.keys is not None:
            key = tail_key(args, kwargs)
            if key is None or TAIL_CODEC.match_key(key) not in self.keys:
                return FallbackReason.NO_WORKLOAD
        if self.reason is not None:
            return self.reason
        return SimpleNamespace(misc={"module_name": "tests_tail_gather_kernel.kernel"})

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.result is not None:
            return self.result
        rows = args[0].shape[0]
        self.outputs.append(tuple(torch.full((rows, TAIL_HIDDEN), v, dtype=BF16) for v in (2.0, 3.0)))
        return self.outputs[-1]


@pytest.fixture
def tail_read(monkeypatch):
    """sglang's gather_tail_read as the route reads it: rank 3 of a TP group of eight, whose other ranks'
    dispatchers answer ``others`` (None where one serves) when the ranks gather their verdicts (``gathers``
    counted); a graph capture or not (``capturing``); the attention read's modules; the op's stand-in, its kernel's
    runtime recording each set-up (``setups``, which fails unless ``sets_up``); sglang's own call (``own``)."""
    state = SimpleNamespace(
        capturing=False,
        others=[None] * TAIL_TP,
        gathers=0,
        setups=[],
        sets_up=True,
        own=[],
        op=TailGatherOp(),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state.capturing)
    group = SimpleNamespace(world_size=TAIL_TP, rank_in_group=TAIL_RANK, cpu_group="the TP group's CPU group")
    context = ModuleType("sglang.srt.runtime_context")
    context.get_parallel = lambda: SimpleNamespace(tp_group=group)
    hip = ModuleType("sglang.srt.layers.attn_residual_hip")
    hip.get_fp32_norm_weight = lambda norm: norm.fp32_weight
    hip.StagedRead = lambda *fields: fields
    residual = ModuleType("sglang.srt.layers.attn_residual")
    residual.get_cw = lambda proj, norm: proj.cw
    runtime = ModuleType("tests_tail_gather_kernel.runtime")

    def setup(cpu_group, rank, world, device):
        state.setups.append((cpu_group, rank, world, device))
        return SimpleNamespace() if state.sets_up else None  # None: the ranks agreed it cannot be set up

    runtime.setup = setup
    for module in (context, hip, residual, runtime):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    def all_gather_object(out, obj, group):
        assert group == "the TP group's CPU group"
        state.gathers += 1
        out[:] = [obj if r == TAIL_RANK else state.others[r] for r in range(TAIL_TP)]

    distributed = SimpleNamespace(get_world_size=lambda group: TAIL_TP, all_gather_object=all_gather_object)
    monkeypatch.setattr(tail_gather, "dist", distributed)
    monkeypatch.setattr(tail_gather, "ROUTE", SimpleNamespace(verdicts={}, groups={}, said=set()))
    monkeypatch.setattr(tail_gather, "kimi_k3_tail_gather_attn_res", state.op)
    state.sglangs = lambda *args: state.own.append(args) or "sglang's stream"
    return state


def tail_call(rows, nvb=4, write=False, bank=None, **changed):
    """gather_tail_read's arguments after the module: a projected tail (no partials) of a bf16 part on the GPU,
    unless ``changed`` says otherwise."""
    gen = torch.Generator().manual_seed(rows)
    shared = torch.randn(rows, TAIL_HIDDEN, generator=gen).to(BF16)
    call = dict(
        bank=SimpleNamespace(
            block_residual=torch.zeros(rows, BANK_ROWS, TAIL_HIDDEN, dtype=BF16) if bank is None else bank,
            num_valid_blocks=nvb,
            staged=None,
        ),
        part=torch.randn(rows, TAIL_HIDDEN // TAIL_TP, generator=gen).to(BF16).as_subclass(OnGpu),
        sq=None,
        shared=shared,
        prefix=shared.flip(0),
        tail_eps=1e-6,
        score_proj=SimpleNamespace(cw=torch.ones(TAIL_HIDDEN)),
        score_norm=SimpleNamespace(variance_epsilon=1e-5),
        out_norm=SimpleNamespace(variance_epsilon=1e-5, fp32_weight=torch.ones(TAIL_HIDDEN)),
        write=write,
        comm="sglang's LL comm",
    )
    return list((call | changed).values())


def tail_lines(caplog, call):
    """The route's log lines of ``call()``, and its answer."""
    before = len(caplog.records)
    answer = call()
    return [r.getMessage() for r in caplog.records[before:] if r.name == tail_gather.__name__], answer


@pytest.mark.parametrize("write", [False, True], ids=["read", "bank_write"])
def test_a_projected_tail_every_rank_serves_is_the_ops_staged_as_sglang_stages_its_own(
    tail_read, caplog, write
):
    """Every rank's dispatcher serves the rows: the op gets sglang's own tensors (the part, the shared output and
    prefix, the bank, the read's fp32 weights) and the read's eps, its stream is returned and the read staged on the
    bank as sglang stages its own; the group is set up once, over the TP group's CPU group, and one line says the
    sizes served. The row count's later calls ask no rank again."""
    call = tail_call(100, nvb=4, write=write)
    bank, part, _, shared, prefix, _, score_proj, score_norm, out_norm, *_ = call
    lines, stream = tail_lines(caplog, lambda: TAIL_READ(tail_read.sglangs, *call))
    ((args, kwargs),) = tail_read.op.calls
    want = (part, shared, prefix, bank.block_residual, score_proj.cw, out_norm.fp32_weight)
    assert len(args) == len(want) and all(a is w for a, w in zip(args, want))
    assert kwargs == dict(score_eps=1e-5, norm_eps=1e-5, n_valid_rows=4, write_bank=write, tp_size=TAIL_TP)
    ((normalized, gathered),) = tail_read.op.outputs
    assert stream is gathered and tail_read.own == []
    assert all(a is w for a, w in zip(bank.staged, (gathered, score_proj, normalized, write), strict=True))
    assert tail_read.setups == [("the TP group's CPU group", TAIL_RANK, TAIL_TP, part.device)]
    assert lines == [
        "aklr tail gather read: kimi_k3_tail_gather_attn_res@1.0 serves 100 rows, 4 bank rows"
        + (", bank write" if write else "")
    ]
    lines, _ = tail_lines(caplog, lambda: TAIL_READ(tail_read.sglangs, *tail_call(100, nvb=4, write=write)))
    assert (
        lines == [] and tail_read.gathers == 1 and len(tail_read.setups) == 1 and len(tail_read.op.calls) == 2
    )


def test_the_served_decode_sizes_are_calls_the_committed_schemas_serve(tail_read):
    """The CPU key: at every row count a decode step serves and every bank state, the contract's own key reads the
    route's call as a workload of the op's committed schemas, as the dispatcher matches them."""
    served = committed_tail_keys()
    for rows in SERVED_TAIL_ROWS:
        bank = torch.zeros(rows, BANK_ROWS, TAIL_HIDDEN, dtype=BF16)
        for nvb, write in BANK_STATES:
            TAIL_READ(tail_read.sglangs, *tail_call(rows, nvb=nvb, write=write, bank=bank))
            key = tail_key(*tail_read.op.calls[-1])
            assert key is not None and TAIL_CODEC.match_key(key) in served, (rows, nvb, write)
    assert tail_read.own == [] and len(tail_read.op.calls) == len(SERVED_TAIL_ROWS) * len(BANK_STATES)


def test_a_row_count_no_committed_schema_states_stands_aside_with_one_line(tail_read, caplog):
    """With the dispatchers answering from the committed schemas: a projected tail's row count that no schema states
    (65 just above sglang's partials limit, a padded bucket that is not one, a prefill's rows) is sglang's on every
    rank, with one line saying its size; the stated ones are the op's, and neither says more at a later call."""
    tail_read.op.keys = committed_tail_keys()
    cases = (65, 70, 75, 240, 250, 384)
    for rows in cases:
        call = tail_call(rows)
        for again in (False, True):
            lines, stream = tail_lines(caplog, lambda call=call: TAIL_READ(tail_read.sglangs, *call))
            said = [line for line in lines if "stands aside" in line]
            if rows in SERVED_TAIL_ROWS:
                assert stream is tail_read.op.outputs[-1][1] and said == []
            else:
                assert stream == "sglang's stream"
                assert said == ([] if again else [f"aklr tail gather read stands aside at {rows} rows, 4 bank rows: "
                                                  "the dispatcher's verdict on some rank: no_workload"])  # fmt: skip
    assert len(tail_read.own) == 2 * sum(rows not in SERVED_TAIL_ROWS for rows in cases)
    assert tail_read.gathers == len(cases)


@pytest.mark.parametrize(
    ("this_rank", "another"),
    [(FallbackReason.NO_WORKLOAD, None), (None, "no_workload"), (None, "not_qualified")],
    ids=["this_rank", "another_rank", "another_rank_not_qualified"],
)
def test_a_tail_any_rank_declines_is_sglangs_on_every_rank(tail_read, caplog, this_rank, another):
    """One rank's dispatcher declining keeps the call sglang's on every rank, its own arguments untouched, with the
    first declining rank's reason and the sizes said once; nothing is set up, and the verdict is kept."""
    tail_read.op.reason, tail_read.others[6] = this_rank, another
    reason = this_rank.value if this_rank else another
    call = tail_call(90)
    lines, stream = tail_lines(caplog, lambda: TAIL_READ(tail_read.sglangs, *call))
    assert stream == "sglang's stream" and len(tail_read.own) == 1
    assert all(a is c for a, c in zip(tail_read.own[0], call, strict=True))
    assert tail_read.op.calls == [] and tail_read.setups == []
    assert lines == [f"aklr tail gather read stands aside at 90 rows, 4 bank rows: the dispatcher's verdict on some "
                     f"rank: {reason}"]  # fmt: skip
    lines, _ = tail_lines(caplog, lambda: TAIL_READ(tail_read.sglangs, *tail_call(90)))
    assert lines == [] and tail_read.gathers == 1 and len(tail_read.op.asked) == 1


def test_a_tail_not_yet_warmed_is_asked_again(tail_read):
    """A kernel not warmed for the rows yet (a Point's first eager call warms it) is not kept as the verdict."""
    tail_read.op.reason = FallbackReason.NOT_WARMED
    assert TAIL_READ(tail_read.sglangs, *tail_call(80)) == "sglang's stream"
    tail_read.op.reason = None
    assert TAIL_READ(tail_read.sglangs, *tail_call(80)) is tail_read.op.outputs[0][1]
    assert tail_read.gathers == 2 and len(tail_read.own) == 1


@pytest.mark.parametrize(
    ("changed", "why"),
    [
        (dict(sq=torch.zeros(100, 1)), "the split-K partials' tail (sglang's rows up to its partials limit)"),
        (dict(prefix=None), "no prefix"),
        (
            dict(part=torch.zeros(100, TAIL_HIDDEN // TAIL_TP).as_subclass(OnGpu)),
            "not a contiguous bf16 GPU tail",
        ),
        (dict(part=torch.zeros(100, TAIL_HIDDEN // TAIL_TP, dtype=BF16)), "not a contiguous bf16 GPU tail"),
        (
            dict(part=torch.zeros(TAIL_HIDDEN // TAIL_TP, 100, dtype=BF16).as_subclass(OnGpu).mT),
            "not a contiguous bf16 GPU tail",
        ),
        (dict(world_size=4), "a TP group of 4 ranks"),
    ],
    ids=["partials", "no_prefix", "float32", "on_the_cpu", "strided", "tp4"],
)
def test_tails_the_op_does_not_take_are_sglangs_before_any_rank_is_asked(tail_read, caplog, changed, why):
    """The partials' tail (sglang's rows up to its partials limit), no prefix, a part that is not a contiguous bf16
    GPU matrix, a TP group of other than eight: sglang's own call, no dispatcher asked and nothing gathered."""
    if "world_size" in changed:
        get_parallel = sys.modules["sglang.srt.runtime_context"].get_parallel
        get_parallel().tp_group.world_size = changed.pop("world_size")
    lines, stream = tail_lines(caplog, lambda: TAIL_READ(tail_read.sglangs, *tail_call(100, **changed)))
    assert stream == "sglang's stream" and tail_read.op.asked == [] and tail_read.gathers == 0
    assert lines == [f"aklr tail gather read stands aside at 100 rows, 4 bank rows: {why}"]


def test_a_capture_before_the_groups_set_up_is_sglangs_and_the_next_eager_call_sets_it_up(tail_read, caplog):
    """The peer memory is set up at an eager call: a row count first reached inside a capture is sglang's there;
    once an eager call set the group up, captured calls are the op's."""
    tail_read.capturing = True
    lines, stream = tail_lines(caplog, lambda: TAIL_READ(tail_read.sglangs, *tail_call(110)))
    assert stream == "sglang's stream" and tail_read.setups == []
    assert lines == [
        "aklr tail gather read stands aside at 110 rows, 4 bank rows: first reached inside a graph capture: the peer "
        "memory is set up at an eager call"
    ]
    tail_read.capturing = False
    TAIL_READ(tail_read.sglangs, *tail_call(200))
    tail_read.capturing = True
    TAIL_READ(tail_read.sglangs, *tail_call(110))
    assert len(tail_read.setups) == 1 and len(tail_read.op.calls) == 2 and len(tail_read.own) == 1


def test_a_group_the_ranks_could_not_set_up_keeps_every_tail_with_sglang(tail_read, caplog):
    """The ranks agreed the peer memory cannot be set up: every call is sglang's, the set-up never asked again."""
    tail_read.sets_up = False
    for rows in (100, 240):
        lines, stream = tail_lines(caplog, lambda rows=rows: TAIL_READ(tail_read.sglangs, *tail_call(rows)))
        assert stream == "sglang's stream" and lines == [
            f"aklr tail gather read stands aside at {rows} rows, 4 bank rows: the peer memory could not be set up on "
            "some rank"
        ]
    assert len(tail_read.setups) == 1 and tail_read.op.calls == []


def test_a_rank_whose_dispatcher_declines_a_call_the_ranks_agreed_on_raises(tail_read):
    """The other ranks have launched the kernel, which waits for this one: the call is not quietly sglang's."""
    tail_read.op.result = FallbackReason.NOT_WARMED
    with pytest.raises(RuntimeError, match="the others have launched it"):
        TAIL_READ(tail_read.sglangs, *tail_call(100))
    assert tail_read.own == []
