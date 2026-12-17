# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A DeepSeek-V4.1 target step of 12 to 48 rows token parallel on vLLM (CPU): vLLM's model forward runs its layers
through its mono decode (``DSV41MonoLayer.forward``, whose calls reach the mono layer's route), an index source's
with its selection between its two launches, and the DSpark draft captures three layers' inputs. The route runs the
whole step token parallel, every layer by the token-parallel ops and the step's hidden state and captures gathered at
its end, where every layer runs vLLM's mono decode, both Engram layers' projections are engram_kv's and the ranks agree
the dispatcher serves every kind of launch and the gather; else every layer of the step is vLLM's."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook, ranks
from aklr.plugins.vllm.models.deepseek_v41.engram_kv import api as engram_api
from aklr.plugins.vllm.models.deepseek_v41.mono_layer import api as mono_api
from aklr.plugins.vllm.models.deepseek_v41.tokpar import api

MODEL = "vllm.models.deepseek_v41.amd.model.DeepseekV4Model"
RUNNER = "vllm.models.deepseek_v41.amd.mono.runner.DSV41MonoLayer"


def _route(module, callee):
    (route,) = [
        d.route for d in hook.routes() if d.route.__module__ == module.__name__ and d.callee == callee
    ]
    return route


STEP = _route(api, f"{MODEL}.forward")
RUN_LAYERS, FORWARD = _route(mono_api, f"{MODEL}._run_layers"), _route(mono_api, f"{RUNNER}.forward")
TP, HC, HIDDEN, HEADS, ROWS = 4, 4, 5120, 16, 20
# layer 0 the first, 1 an Engram write, 2 an index source; DSpark captures the inputs of 3, 4 and 5
RATIOS, ENGRAM, INDEX, CAPTURES = (0, 0, 2, 2, 1, 1), 1, 2, (3, 4, 5)
OUTS = ("out", "residual_out", "post_out", "comb_out", "pre_out")


class Op:
    """A token-parallel op as the route sees it: dispatch's verdict (``reason``: None when it serves, ``reasons``:
    one a call of serving first), its calls by name, each answering outputs made of its inputs."""

    def __init__(self, name, log):
        self.name, self.log, self.reason, self.reasons, self.asked, self.calls = name, log, None, [], 0, []

    def serving(self, *args, **kwargs):
        self.asked += 1
        reason = self.reasons.pop(0) if self.reasons else self.reason
        return reason or SimpleNamespace(misc={"module_name": f"kernels.{self.name}.kernel"})

    def __call__(self, *args, **kwargs):
        self.calls.append(kwargs if not args else dict(zip(("hidden", "aux_0", "aux_1", "aux_2"), args)))
        self.log.append(self.name)
        if self.name == "gather":
            return torch.stack(args) + 1
        rows = kwargs["positions"].shape[0]
        if self.name == "front":
            return (
                torch.full((rows, HC, HIDDEN), 3.0), torch.ones(rows, HC), torch.ones(rows, HC, HC),
                torch.ones(rows, HC), torch.full((rows, HIDDEN), 4.0), torch.full((rows, 1280), 5.0),
            )  # fmt: skip
        stream = kwargs["residual_mid"] if self.name == "back" else kwargs["residual"]
        return (
            torch.full((rows, HIDDEN), float(len(self.log))), stream + 1, torch.ones(rows, HC, 1),
            torch.ones(rows, HC, HC), torch.ones(rows, HC),
        )  # fmt: skip


@pytest.fixture
def ops(monkeypatch):
    log = []
    fakes = {kind: Op(kind, log) for kind in ("layer", "front", "back", "gather")}
    for kind, name in (
        ("layer", "deepseek_v41_tokpar_layer"),
        ("front", "deepseek_v41_tokpar_front"),
        ("back", "deepseek_v41_tokpar_back"),
        ("gather", "deepseek_v41_row_gather"),
    ):
        monkeypatch.setattr(api, name, fakes[kind])
    fakes["log"] = log
    return fakes


@pytest.fixture
def vllm(monkeypatch):
    """vLLM's TP group of four on the default group, every rank answering as this one (``said``: what rank 1 says
    at the next agreements), outside a capture; its mono decode's helpers; both Engram layers' projections
    engram_kv's (``kept``); the gather's group set up (``group``). The ranks keep their agreed verdicts for as long
    as the process lives: a test that needs a kind's verdict agreed anew takes a row count of its own."""
    seen = SimpleNamespace(kept=True, group=object(), said=[])
    tp_group = SimpleNamespace(cpu_group=object(), world_size=TP, rank_in_group=0)
    mono_decode = types.ModuleType("vllm.models.deepseek_v41.amd.mono_decode")
    vars(mono_decode).update(flush=lambda: None, _record_view=lambda kv, block: kv)
    amd = types.ModuleType("vllm.models.deepseek_v41.amd")
    amd.mono_decode = mono_decode
    distributed = types.ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: tp_group
    forward_context = types.ModuleType("vllm.forward_context")  # read where an index layer's call is vLLM's
    forward_context.get_forward_context = lambda: SimpleNamespace(attn_metadata=None)
    for module in (mono_decode, amd, distributed, forward_context):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: TP)

    def all_gather_object(gathered, obj, group=None):
        assert group is tp_group.cpu_group
        gathered[:] = [obj] * len(gathered)
        if seen.said:
            gathered[1] = seen.said.pop(0)

    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(engram_api, "kept", lambda engram, n_tokens: seen.kept)
    monkeypatch.setattr(ranks, "group", lambda device, package, groups, what, contract_id: seen.group)
    return seen


def _weights(ratio):
    t = torch.zeros
    attn = SimpleNamespace(
        wqkv=t(1), wqkv_scale=t(1), q_norm=t(1), kv_norm=t(1), wq_b=t(HEADS * 512, 1), wq_b_scale=t(1),
        cos_sin=t(1), attn_sink=t(HEADS), wo_a=t(1), wo_a_scale=t(1), wo_b=t(1), wo_b_scale=t(1), ratio=ratio,
    )  # fmt: skip
    names = (
        "hc_attn_fn", "hc_attn_scale", "hc_attn_base", "attn_norm", "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base",
        "ffn_norm", "gate_w", "bias", "w13", "w13_s", "w2", "w2_s", "sgu", "sgu_s", "sw2", "sw2_s",
    )  # fmt: skip
    return SimpleNamespace(attn=attn, **{n: t(1) for n in names})


RUNNER_ = SimpleNamespace(
    pending=False, timeline=False, generic=False, experts=384, topk=6, tp=TP, swa_width=128,
    first_pre_mix=lambda rows: torch.zeros(rows, HC),
)  # fmt: skip


class Layer:
    """A decoder layer under vLLM's mono decode (``MonoDecodeLayer.__call__``): its call reaches the mono layer's
    route (``reaches``), whose fallback runs vLLM's runner (``vllm`` counts them); an index source hands its
    selection (``selected`` records what it was given)."""

    def __init__(self, index, model):
        self.index, self.model, self.reaches, self.vllm, self.selected = index, model, True, 0, []
        self.decode_only = True  # vLLM's mono decode runs the step as a decode-only one
        ratio = RATIOS[index]
        self.engram = object() if index == ENGRAM else None
        kv = torch.zeros(8, 64, 584, dtype=torch.uint8)
        self.swa = SimpleNamespace(
            slot_mapping=None, block_size=64, decode_swa_indices=torch.zeros(64, 1, 128, dtype=torch.int32),
            decode_swa_lens=torch.zeros(64, dtype=torch.int32), token_to_req_indices=torch.zeros(64, dtype=torch.int32),
        )  # fmt: skip
        self.comp = SimpleNamespace(block_size=128, block_table=torch.zeros(8, 4, dtype=torch.int32))
        linears = {n: SimpleNamespace(weight_preshuffled=None) for n in ("fused_wqa_wkv", "wq_b", "wo_b")}
        self.attn = SimpleNamespace(
            indexer=object() if index == INDEX else None, compress_ratio=ratio,
            topk_indices_buffer=torch.zeros(64, 512, dtype=torch.int32), _compressed_kv_cache=lambda: kv,
            swa_cache_layer=SimpleNamespace(kv_cache=kv), **linears,
        )  # fmt: skip
        self.kv, self.w = kv, _weights(ratio)
        self.mono = SimpleNamespace(
            ffn_only=False, draft=False, weights=lambda layer: self.w,
            _whole_step=lambda layer, rows: (None if self.decode_only else "mixed", self.swa, self.comp),
        )  # fmt: skip

    def __call__(self, x, positions, input_ids, pre, post, comb, residual, hashes, mask):
        fold = True
        if residual is None:
            residual = x[:, None].expand(-1, HC, -1).contiguous()
            pre = RUNNER_.first_pre_mix(x.shape[0])
            post = comb = pre
            fold = False
        elif self.engram is not None:
            fold = False
        if not self.reaches:
            self.vllm += 1
            return x + 1, residual + 1, post, comb, pre
        kw = {}
        if self.attn.indexer is not None:
            kw["select"] = lambda normed, qr: self.selected.append((normed, qr))
        if self.attn.compress_ratio:
            kw.update(topk_indices=self.attn.topk_indices_buffer, comp_cache=self.kv,
                      comp_block_table=self.comp.block_table)  # fmt: skip
        out = FORWARD(RUNNER_, self.w, x, residual, post, comb, pre, positions, self.swa.slot_mapping, self.kv,
                      self.swa.decode_swa_indices, self.swa.decode_swa_lens, self.swa.token_to_req_indices, fold=fold,
                      **kw)  # fmt: skip
        if isinstance(out, FallbackReason):
            self.vllm += 1
            n = x.shape[0]
            return x + 1, residual + 1, torch.ones(n, HC, 1), torch.ones(n, HC, HC), torch.ones(n, HC)
        return out


class Model:
    """vLLM's target model (``DeepseekV4Model``) as the route reads it; its forward (``forward``) runs the layers
    through the mono layer's ``_run_layers`` route, then its post, collapse and norm (here: the streams' mean)."""

    def __init__(self):
        self.layers = [Layer(i, self) for i in range(len(RATIOS))]
        self.start_layer, self.end_layer, self.use_sequence_parallel = 0, len(self.layers), False
        self._mtp_hidden_buffer, self.aux_hidden_state_layers = None, CAPTURES
        self.decoder_replay_layers, self.decoder_replay_start = None, len(self.layers)

    def mhc_post(self, x, residual, post, comb):
        return residual

    def forward(
        self, input_ids, positions, intermediate_tensors, inputs_embeds=None, lookback_token_ids=None
    ):
        x = torch.randn(positions.shape[0], HIDDEN)
        for layer in self.layers:  # the step's slots
            layer.swa.slot_mapping = positions.clone()
        hidden, residual, *_, aux, _, _ = RUN_LAYERS(
            self, range(len(self.layers)), x, positions, input_ids, None, None, None, None, None, None, len(x)
        )
        self.hidden = residual.mean(dim=1)
        return self.hidden, aux


@pytest.fixture
def model(monkeypatch):
    m = Model()
    monkeypatch.setattr(api, "original", lambda route: Model.forward)
    return m


def step(model, rows=ROWS):
    return STEP(model, torch.arange(rows), torch.arange(rows), None)


def test_a_step_of_too_few_or_too_many_rows_or_rows_not_split_evenly_is_vllms(ops, vllm, model):
    for rows in (8, 18, 52):
        assert step(model, rows) is FallbackReason.OUT_OF_CONTRACT
    assert ops["log"] == [] and all(op.asked == 0 for op in (ops["layer"], ops["front"], ops["back"]))


def test_every_layer_runs_token_parallel_and_the_step_ends_gathered(ops, vllm, model):
    hidden, aux = step(model)
    assert ops["log"] == ["layer", "layer", "front", "back", "layer", "layer", "layer", "gather"]
    assert all(layer.vllm == 0 for layer in model.layers)
    # the first layer and the Engram write's take the residual settled; the captures go to their layers' calls
    calls = ops["layer"].calls
    assert [c["fold"] for c in calls] == [False, False, True, True, True]
    assert [c["capture"] for c in calls] == [False, False, True, True, True]
    assert [c["ratio"] for c in calls] == [0, 0, 2, 1, 1]
    # the index source: vLLM's selection between its launches, on the front's normed input and qr; the back on the
    # front's qr and streams and the layer's wq_b, which the front leaves to it
    (front,), (back,) = ops["front"].calls, ops["back"].calls
    ((normed, qr),) = model.layers[INDEX].selected
    assert torch.equal(normed, torch.full((ROWS, HIDDEN), 4.0)) and torch.equal(
        qr, torch.full((ROWS, 1280), 5.0)
    )
    assert back["qr"] is qr and back["ratio"] == 2 and "q" not in back
    assert "wqb" not in front and back["wqb"] is model.layers[INDEX].w.attn.wq_b
    assert torch.equal(back["residual_mid"], torch.full((ROWS, HC, HIDDEN), 3.0))
    assert back["topk_indices"].shape == (ROWS, 512) and front["fold"] is True
    # the gather: the model's hidden state and the three captures, each every row on return
    (gathered,) = ops["gather"].calls
    assert gathered["hidden"] is model.hidden
    assert all(gathered[f"aux_{i}"] is calls[2 + i]["aux"] for i in range(3))
    expected = torch.stack([model.hidden, *(calls[2 + i]["aux"] for i in range(3))]) + 1
    assert torch.equal(hidden, expected[0]) and len(aux) == 3
    assert all(torch.equal(a, e) for a, e in zip(aux, expected[1:], strict=True))


def test_a_kind_the_dispatcher_declines_leaves_the_whole_step_to_vllm(ops, vllm, model):
    ops["back"].reason = FallbackReason.NOT_QUALIFIED
    hidden, aux = step(model, 24)
    assert ops["log"] == []
    assert [layer.vllm for layer in model.layers] == [1] * len(RATIOS)
    assert hidden is model.hidden and len(aux) == 3


def test_a_kind_another_rank_declines_leaves_the_whole_step_to_vllm(ops, vllm, model):
    vllm.said[:] = [
        None,
        FallbackReason.NO_WORKLOAD.value,
    ]  # the second kind agreed: the index source's front
    step(model, 28)
    assert ops["log"] == [] and [layer.vllm for layer in model.layers] == [1] * len(RATIOS)


def test_the_gathers_verdict_leaves_the_step_to_vllm(ops, vllm, model):
    ops["gather"].reason = FallbackReason.NOT_MEASURED
    step(model, 32)
    assert ops["log"] == [] and [layer.vllm for layer in model.layers] == [1] * len(RATIOS)


def test_the_gathers_peer_memory_not_set_up_leaves_the_step_to_vllm(ops, vllm, model):
    vllm.group = None
    step(model, 36)
    assert ops["log"] == [] and [layer.vllm for layer in model.layers] == [1] * len(RATIOS)


def test_an_engram_projection_not_engram_kvs_leaves_the_step_to_vllm(ops, vllm, model):
    vllm.kept = False
    step(model)
    assert ops["log"] == [] and [layer.vllm for layer in model.layers] == [1] * len(RATIOS)


def test_a_layer_not_under_vllms_mono_decode_leaves_the_step_to_vllm(ops, vllm, model):
    model.layers[4].decode_only = False
    step(model)
    assert ops["log"] == [] and [layer.vllm for layer in model.layers] == [1] * len(RATIOS)


def test_each_kind_is_agreed_once(ops, vllm, model):
    step(model, 44)
    step(model, 44)
    # layers 0 and 1 are one kind, and 4 and 5
    assert (ops["layer"].asked, ops["front"].asked, ops["back"].asked, ops["gather"].asked) == (3, 1, 1, 1)
    assert ops["log"].count("gather") == 2


def test_a_kind_not_warmed_is_agreed_again(ops, vllm, model):
    ops["layer"].reasons[:] = [FallbackReason.NOT_WARMED]  # the first layer's kind, at the first step
    step(model, 48)
    assert ops["log"] == []
    step(model, 48)
    assert ops["log"].count("gather") == 1


def test_a_layer_whose_call_leaves_the_route_fails_the_step(ops, vllm, model):
    model.layers[3].reaches = False
    with pytest.raises(RuntimeError, match="5 of the step's 6 layers"):
        step(model)


def test_a_call_outside_a_token_parallel_step_is_the_mono_layers(ops, vllm, model, monkeypatch):
    """A layer's call with no token-parallel step in progress (a step the route does not take, or the DSpark
    draft's) goes on through the mono layer's route."""
    asked = []
    monkeypatch.setattr(
        mono_api.deepseek_v41_mono_layer,
        "serving",
        lambda *a, **k: asked.append(k) or FallbackReason.NOT_WARMED,
    )
    layer, rows = model.layers[3], 6
    out = FORWARD(RUNNER_, layer.w, torch.zeros(rows, HIDDEN), torch.zeros(rows, HC, HIDDEN), torch.ones(rows, HC, 1),
                  torch.ones(rows, HC, HC), torch.ones(rows, HC), torch.arange(rows), torch.arange(rows), layer.kv,
                  layer.swa.decode_swa_indices, layer.swa.decode_swa_lens, layer.swa.token_to_req_indices,
                  topk_indices=layer.attn.topk_indices_buffer, comp_cache=layer.kv,
                  comp_block_table=layer.comp.block_table)  # fmt: skip
    assert out is FallbackReason.NOT_WARMED and len(asked) == 1 and ops["log"] == []
