# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1-Flash's DSpark draft head on vLLM (CPU): the FP8 copy of the LM head ``logits`` makes and keeps, what
it hands deepseek_v41_draft_head, and where vLLM's head runs instead (``logits`` answers None).

``logits`` keeps the copies and the dispatcher's verdicts for the process; every test starts from none
(``api.forget``)."""

import logging
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.models.deepseek_v41.draft_head import api
from aklr.plugins.vllm.models.deepseek_v41.draft_head.contract import DEEPSEEK_V41_DRAFT_HEAD

COLS, WIDTH, TOKENS, ROWS, EPS = 48, 32, 12, 5, 1e-20
BF16 = torch.bfloat16


class RMSNorm(torch.nn.Module):
    """vLLM's RMSNorm as ``logits`` reads it."""

    def __init__(self, width, eps):
        super().__init__()
        self.weight = torch.nn.Parameter((torch.rand(width) + 0.5).to(BF16))
        self.has_weight, self.variance_size_override, self.variance_epsilon = True, None, eps


class UnquantizedEmbeddingMethod:
    pass


class Op:
    """The op as ``logits`` sees it: its calls, what its dispatcher answers, a marker of each call as its logits."""

    def __init__(self):
        self.calls, self.asked, self.reason = [], [], None

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return torch.full((args[1].shape[0], args[2].shape[0]), float(len(self.calls)), dtype=BF16)

    def serving(self, *args, **kwargs):
        self.asked.append((args, kwargs))
        if self.reason is not None:
            return self.reason
        return SimpleNamespace(misc={"module_name": "tests_dsv41_draft_head_kernel.kernel"})


def _install(monkeypatch, name, **attrs):
    parts = name.split(".")
    for i in range(1, len(parts)):
        parent = ".".join(parts[:i])
        if parent not in sys.modules:
            monkeypatch.setitem(sys.modules, parent, types.ModuleType(parent))
    module = types.ModuleType(name)
    vars(module).update(attrs)
    monkeypatch.setitem(sys.modules, name, module)


@pytest.fixture
def vllm(monkeypatch):
    """vLLM's layers as ``logits`` reads them, no graph being captured (``state.capturing``)."""
    api.forget()
    state = SimpleNamespace(capturing=False)
    _install(monkeypatch, "vllm.model_executor.layers.layernorm", RMSNorm=RMSNorm)
    _install(
        monkeypatch,
        "vllm.model_executor.layers.vocab_parallel_embedding",
        UnquantizedEmbeddingMethod=UnquantizedEmbeddingMethod,
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state.capturing)
    yield state
    api.forget()


@pytest.fixture
def op(monkeypatch, vllm):
    fake = Op()
    monkeypatch.setattr(api, "deepseek_v41_draft_head", fake)
    return fake


class Draft(torch.nn.Module):
    """The DSpark draft model as ``logits`` reads it: this rank's LM head rows, the final norm, the processor."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.lm_head = torch.nn.Module()
        self.lm_head.weight = torch.nn.Parameter((torch.randn(COLS, WIDTH) * 0.05).to(BF16))
        self.lm_head.bias = None
        self.lm_head.quant_method = UnquantizedEmbeddingMethod()
        self.model = torch.nn.Module()
        self.model.norm = RMSNorm(WIDTH, EPS)
        self.logits_processor = SimpleNamespace(head_dtype=None)


def operands():
    return torch.randn(TOKENS, WIDTH).to(BF16), torch.arange(ROWS, dtype=torch.int64) * 2


def test_the_contract_writes_bf16_logits_a_row_a_draft_step():
    assert DEEPSEEK_V41_DRAFT_HEAD.op_type == "draft_head"
    assert tuple(DEEPSEEK_V41_DRAFT_HEAD.outputs) == ("logits",)
    assert DEEPSEEK_V41_DRAFT_HEAD.outputs["logits"].shape == ("n_rows", "n_cols")


def test_the_op_gets_the_rows_and_the_heads_fp8_copy_times_the_norm_weight(vllm, op):
    """The draft head's hidden states and the rows of the draft steps as vLLM's, no copy; the LM head rows times the
    final norm's weight in FP8 E4M3 at a float32 scale a row, the largest magnitude of each row at 448; the norm's
    epsilon."""
    draft, (hidden, rows) = Draft(), operands()
    out = api.logits(draft, hidden, rows, None)
    assert torch.equal(out, torch.full((ROWS, COLS), 1.0, dtype=BF16))
    ((taken_hidden, taken_rows, weight, scale), kwargs), *_ = op.calls
    assert taken_hidden is hidden and taken_rows is rows and kwargs == {"eps": EPS}
    assert weight.dtype == torch.float8_e4m3fn and weight.shape == (COLS, WIDTH)
    assert scale.dtype == torch.float32 and scale.shape == (COLS,)
    folded = draft.lm_head.weight.float() * draft.model.norm.weight.float()
    assert torch.allclose(weight.float().abs().amax(1), torch.full((COLS,), 448.0))
    assert torch.allclose(weight.float() * scale[:, None], folded, rtol=2**-3, atol=0)


def test_the_copy_is_made_once_a_draft(vllm, op):
    draft = Draft()
    api.logits(draft, *operands(), None)
    api.logits(draft, *operands(), None)
    (first, _), (second, _) = op.calls
    assert first[2] is second[2] and first[3] is second[3]
    api.logits(Draft(), *operands(), None)
    assert op.calls[2][0][2] is not first[2]


def test_the_copy_is_said_once_by_the_first_rank(monkeypatch, vllm, op, caplog):
    """Once every rank made its copy, TP rank 0 says so as a warning, which shows at any vLLM log level."""
    with caplog.at_level(logging.WARNING):
        draft = Draft()
        api.logits(draft, *operands(), None)
        api.logits(draft, *operands(), None)
    assert caplog.text.count("FP8 copy of the LM head") == 1
    caplog.clear()
    api.forget()
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 4)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 1)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda gathered, obj, group=None: gathered.__setitem__(slice(None), [obj] * 4),
    )
    with caplog.at_level(logging.WARNING):
        assert api.logits(Draft(), *operands(), object()) is not None
    assert "aklr" not in caplog.text


def test_a_graph_captured_before_the_copy_keeps_vllms_head(vllm, op):
    """The copy is made at an eager call, never inside a capture: until then a capture keeps vLLM's head."""
    vllm.capturing = True
    draft = Draft()
    assert api.logits(draft, *operands(), None) is None
    assert op.calls == []
    vllm.capturing = False
    assert api.logits(draft, *operands(), None) is not None
    vllm.capturing = True
    assert api.logits(draft, *operands(), None) is not None
    assert len(op.calls) == 2


def changed(case):
    draft = Draft()
    head, norm = draft.lm_head, draft.model.norm
    if case == "quantized_head":
        head.quant_method = object()
    elif case == "float32_head":
        head.weight = torch.nn.Parameter(head.weight.float())
    elif case == "head_bias":
        head.bias = torch.nn.Parameter(torch.zeros(COLS, dtype=BF16))
    elif case == "float32_logits":
        draft.logits_processor.head_dtype = torch.float32
    elif case == "other_norm":
        draft.model.norm = torch.nn.LayerNorm(WIDTH)
    elif case == "unweighted_norm":
        norm.has_weight = False
    elif case == "partial_variance":
        norm.variance_size_override = WIDTH // 2
    return draft


@pytest.mark.parametrize(
    "case",
    [
        "quantized_head",
        "float32_head",
        "head_bias",
        "float32_logits",
        "other_norm",
        "unweighted_norm",
        "partial_variance",
    ],
)
def test_a_head_the_op_does_not_take_stays_vllms(vllm, op, case):
    """A quantized LM head or one not of bf16 rows, a bias, logits in float32, a final norm other than vLLM's
    weighted RMSNorm over the whole row: vLLM's head, the op never asked."""
    assert api.logits(changed(case), *operands(), None) is None
    assert op.asked == [] and op.calls == []


def test_a_copy_that_does_not_fit_on_some_rank_keeps_every_ranks_head_vllms(monkeypatch, vllm, op):
    """Where another rank could not make its copy, this rank keeps vLLM's head too: the ranks draft alike."""
    said = [True, False, True, True]

    def all_gather_object(gathered, obj, group=None):
        # the dispatcher's verdicts (every rank serves: None), then whether each rank made its copy
        gathered[:] = said if isinstance(obj, bool) else [obj] * len(said)

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: len(said))
    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    draft = Draft()
    assert api.logits(draft, *operands(), object()) is None
    assert api.logits(draft, *operands(), object()) is None
    assert op.calls == []


def test_a_call_the_dispatcher_declines_keeps_vllms_head_and_makes_no_copy(vllm, op, caplog):
    """The verdict is asked before the copy exists, on views of the bf16 head's bytes with the copy's shapes, dtypes
    and strides: a head the dispatcher never serves gets no copy."""
    op.reason = FallbackReason.NO_WORKLOAD
    draft = Draft()
    with caplog.at_level(logging.WARNING):
        assert api.logits(draft, *operands(), None) is None
        assert api.logits(draft, *operands(), None) is None
    assert op.calls == [] and len(op.asked) == 1 and "FP8 copy" not in caplog.text
    ((_, _, weight, scale), _), *_ = op.asked
    head = draft.lm_head.weight
    assert weight.dtype == torch.float8_e4m3fn and weight.shape == head.shape and weight.is_contiguous()
    assert scale.dtype == torch.float32 and scale.shape == (COLS,)
    assert weight.data_ptr() == head.data_ptr() == scale.data_ptr()


def test_forget_makes_the_copy_anew(vllm, op):
    draft = Draft()
    api.logits(draft, *operands(), None)
    with torch.no_grad():
        draft.lm_head.weight.mul_(2)
    api.forget()
    api.logits(draft, *operands(), None)
    (_, first), (_, second) = (call[0][2:] for call in op.calls)
    assert torch.allclose(second, 2 * first)
