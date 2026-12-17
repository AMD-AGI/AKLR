# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSpark captures of DeepSeek-V4.1's target layers on vLLM (CPU): vLLM's ``DeepseekV4Model._run_layers`` takes
the hidden state the draft reads of a layer's input as the mean over the streams of the post owed to it, between two
layers' calls. The route hands a capture to the next layer's call where that call reaches the mono layer's route (its
launch writes it, or its fallback makes vLLM's), and makes vLLM's capture where the call does not reach that route,
or where the call does not take it."""

import inspect
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.deepseek_v41.mono_layer import api

MODEL = "vllm.models.deepseek_v41.amd.model.DeepseekV4Model"
RUNNER = "vllm.models.deepseek_v41.amd.mono.runner.DSV41MonoLayer"


def _route(callee):
    (route,) = [d.route for d in hook.routes() if d.route.__module__ == api.__name__ and d.callee == callee]
    return route


RUN_LAYERS, FORWARD = _route(f"{MODEL}._run_layers"), _route(f"{RUNNER}.forward")
ROWS, HC, HIDDEN, LAYERS = 3, 4, 8, 4


@pytest.fixture(autouse=True)
def mono_decode(monkeypatch):
    """vLLM's mono decode module: its flush of a merged launch, none pending here, and its test of a layer pair
    whose calls vLLM hooks together (none here)."""
    module = types.ModuleType("vllm.models.deepseek_v41.amd.mono_decode")
    vars(module).update({"flush": lambda: None, "_hooked": lambda layer, nxt: False})
    monkeypatch.setitem(sys.modules, module.__name__, module)


class Model:
    """vLLM's model: its layers, the layers DSpark captures the input of, and its post (on the CPU), each call of
    which is logged with the layer call it ran in (None: between the calls)."""

    def __init__(self, layers, captures=(2,)):
        self.layers, self.aux_hidden_state_layers, self.posts = layers, captures, []
        self.use_sequence_parallel, self.decoder_replay_layers, self.decoder_replay_start = (
            False,
            None,
            LAYERS,
        )
        for layer in layers:
            layer.model = self

    def mhc_post(self, x, residual, post, comb):
        self.posts.append(next((layer.index for layer in self.layers if layer.running), None))
        return post * x[:, None] + torch.einsum("tjk,tjd->tkd", comb, residual)


class Layer:
    """A decoder layer: its outputs from its inputs. ``takes``: whether its call takes a capture (a mono layer's,
    not an index layer's); ``reaches``: whether the call reaches the mono layer's route (AKLR not standing aside),
    whose runner declines it here, so the route's fallback makes vLLM's capture."""

    def __init__(self, index, takes=True, reaches=True):
        self.index, self.reaches, self.calls, self.running = index, reaches, 0, False
        self.attn = SimpleNamespace(indexer=None if takes else object())
        self.engram = None
        self.mono = SimpleNamespace(ffn_only=False, _whole_step=lambda layer, rows: (None, None, None))

    def __call__(self, x, positions, input_ids, pre, post, comb, residual, hashes, mask):
        self.calls, self.running = self.calls + 1, True
        if self.reaches:
            runner = SimpleNamespace(pending=True, timeline=False, generic=False)
            reason = FORWARD(
                runner, None, x, residual, post, comb, pre, positions, None, None, None, None, None
            )
            assert reason is FallbackReason.OUT_OF_CONTRACT
        self.running = False
        return x + 1, residual + 1, post, comb, pre


def inputs():
    torch.manual_seed(0)
    return (
        torch.randn(ROWS, HIDDEN),
        torch.arange(ROWS),
        None,
        torch.rand(ROWS, HC),
        torch.rand(ROWS, HC, 1),
        torch.rand(ROWS, HC, HC),
        torch.randn(ROWS, HC, HIDDEN),
        None,
        None,
        ROWS,
    )


def run(m):
    x, positions, ids, pre, post, comb, residual, hashes, mask, rows = inputs()
    return RUN_LAYERS(m, range(LAYERS), x, positions, ids, pre, post, comb, residual, hashes, mask, rows)


def vllm_capture(m, layer_before):
    """vLLM's capture of layer ``layer_before + 1``'s input: the streams of the post owed after ``layer_before``."""
    x, _, _, _, post, comb, residual, *_ = inputs()
    steps = layer_before + 1
    return Model.mhc_post(m, x + steps, residual + steps, post, comb).mean(dim=1)


def test_the_next_call_takes_the_capture():
    m = Model([Layer(i) for i in range(LAYERS)])
    out = run(m)
    (aux,) = out[5]
    assert m.posts == [2]  # made in layer 2's call, once
    torch.testing.assert_close(aux, vllm_capture(m, 1))
    assert out[6] is None and out[7] is True
    assert [layer.calls for layer in m.layers] == [1] * LAYERS


def test_an_index_layers_call_gets_vllms():
    layers = [Layer(i) for i in range(LAYERS)]
    layers[2] = Layer(2, takes=False)
    m = Model(layers)
    (aux,) = run(m)[5]
    assert m.posts == [None]
    torch.testing.assert_close(aux, vllm_capture(m, 1))


def test_a_capture_the_call_left_is_vllms():
    layers = [Layer(i) for i in range(LAYERS)]
    layers[2] = Layer(2, reaches=False)  # AKLR standing aside: the call reached vLLM's runner alone
    m = Model(layers)
    (aux,) = run(m)[5]
    assert m.posts == [None]
    torch.testing.assert_close(aux, vllm_capture(m, 1))


def test_a_capture_past_the_layers_is_vllms():
    m = Model([Layer(i) for i in range(LAYERS)], captures=(2, LAYERS))
    out = run(m)
    first, last = out[5]
    assert m.posts == [2, None]
    torch.testing.assert_close(first, vllm_capture(m, 1))
    torch.testing.assert_close(last, vllm_capture(m, LAYERS - 1))
    torch.testing.assert_close(out[6].mean(dim=1), last)


def test_steps_without_a_capture_between_two_calls_are_vllms():
    for captures in ((), (LAYERS,)):
        m = Model([Layer(i) for i in range(LAYERS)], captures=captures)
        assert run(m) is FallbackReason.OUT_OF_CONTRACT
        assert all(layer.calls == 0 for layer in m.layers)


# The dense linears a call hands the op: vLLM's MXFP8 linears keep their weight row-major for the mono decode and a
# copy in aiter's (16, 16) preshuffle for aiter's GEMMs (``weight_preshuffled``); the op reads wqkv, wq_b and wo_b
# from the copies where the layer has all three.
DEFERS = _route("vllm.models.deepseek_v41.amd.mono_decode.MonoDecodeLayer._defers")
TP, MONO_ROWS = 4, 6


@pytest.fixture
def tp_group(monkeypatch):
    """vLLM's TP group of four ranks on the default group, every rank answering as this one, outside a capture."""
    module = types.ModuleType("vllm.distributed")
    module.get_tp_group = lambda: SimpleNamespace(cpu_group=object(), world_size=TP)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: TP)

    def all_gather_object(object_list, obj, group=None):
        object_list[:] = [obj] * len(object_list)

    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


def linears(copies):
    """A layer's attention linears; ``copies``: which of fused_wqa_wkv, wq_b and wo_b keep a preshuffled copy."""
    names = ("fused_wqa_wkv", "wq_b", "wo_b")
    return {n: SimpleNamespace(weight_preshuffled=torch.zeros(1) if n in copies else None) for n in names}


def asked(monkeypatch, attn_linears):
    """What the op is asked to serve (its arguments by name) for a ratio-0 layer's call of MONO_ROWS rows through
    vLLM's mono decode, ``_defers`` then the runner's forward, with ``attn_linears`` (``linears``)."""
    seen = []

    def serving(*args, **kwargs):
        seen.append(inspect.signature(api.deepseek_v41_mono_layer).bind_partial(*args, **kwargs).arguments)
        return FallbackReason.NOT_WARMED

    monkeypatch.setattr(api.deepseek_v41_mono_layer, "serving", serving)
    t = torch.zeros
    attn = SimpleNamespace(
        wqkv=t(1), wqkv_scale=t(1), q_norm=t(1), kv_norm=t(1), wq_b=t(2 * 512, 1), wq_b_scale=t(1), cos_sin=t(1),
        attn_sink=t(2), wo_a=t(1), wo_a_scale=t(1), wo_b=t(1), wo_b_scale=t(1), ratio=0,
    )  # fmt: skip
    w = SimpleNamespace(attn=attn, **{n: t(1) for n in (
        "hc_attn_fn", "hc_attn_scale", "hc_attn_base", "attn_norm", "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base",
        "ffn_norm", "gate_w", "bias", "w13", "w13_s", "w2", "w2_s", "sgu", "sgu_s", "sw2", "sw2_s",
    )})  # fmt: skip
    layer = SimpleNamespace(attn=SimpleNamespace(**attn_linears))
    decode = SimpleNamespace(next_layer=None, weights=lambda layer: w)
    runner = SimpleNamespace(
        pending=False, timeline=False, generic=False, experts=384, topk=6, tp=TP, swa_width=128
    )
    assert DEFERS(decode, layer, runner, MONO_ROWS) is FallbackReason.OUT_OF_CONTRACT
    rows = MONO_ROWS
    reason = FORWARD(
        runner, w, t(rows, HIDDEN), t(rows, HC, HIDDEN), t(rows, HC, 1), t(rows, HC, HC), t(rows, HC),
        t(rows, dtype=torch.long), t(rows, dtype=torch.long), t(4, 64, 584, dtype=torch.uint8),
        t(rows, 1, 128, dtype=torch.int32), t(rows, dtype=torch.int32), t(rows, dtype=torch.int32),
    )  # fmt: skip
    assert reason is FallbackReason.NOT_WARMED
    (call,) = seen
    return call, w.attn


def test_a_layer_with_preshuffled_copies_hands_them(monkeypatch, tp_group):
    attn_linears = linears(("fused_wqa_wkv", "wq_b", "wo_b"))
    call, _ = asked(monkeypatch, attn_linears)
    assert call["layout"] == "preshuffled"
    assert call["wqkv"] is attn_linears["fused_wqa_wkv"].weight_preshuffled
    assert call["wqb"] is attn_linears["wq_b"].weight_preshuffled
    assert call["wob"] is attn_linears["wo_b"].weight_preshuffled


def test_a_layer_without_every_copy_hands_the_row_major_weights(monkeypatch, tp_group):
    call, attn = asked(monkeypatch, linears(("fused_wqa_wkv", "wq_b")))
    assert call["layout"] == "moe_shuffled"
    assert call["wqkv"] is attn.wqkv and call["wqb"] is attn.wq_b and call["wob"] is attn.wo_b


# The hand-offs around a DSpark capture. vLLM links no layer to one whose input DSpark captures (``link_layers``'
# ``blocked``), so the call before a captured one would make its MoE's last sum itself and the captured call would read
# it summed. Where the captured call takes the capture (its launch writes it), the route links the two: the call
# before leaves its MoE output as partials, its FFN seam whole (the capture reads every column of the streams), and the
# captured call sums them.
CHAIN_ROWS, CHAIN_LAYERS = 5, 4
API = inspect.signature(api.deepseek_v41_mono_layer)


def weights():
    """A ratio-0 layer's weights as vLLM's mono runner holds them (shapes the route does not read are 1-element)."""
    t = torch.zeros
    attn = SimpleNamespace(
        wqkv=t(1), wqkv_scale=t(1), q_norm=t(1), kv_norm=t(1), wq_b=t(2 * 512, 1), wq_b_scale=t(1), cos_sin=t(1),
        attn_sink=t(2), wo_a=t(1), wo_a_scale=t(1), wo_b=t(1), wo_b_scale=t(1), ratio=0,
    )  # fmt: skip
    return SimpleNamespace(attn=attn, **{n: t(1) for n in (
        "hc_attn_fn", "hc_attn_scale", "hc_attn_base", "attn_norm", "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base",
        "ffn_norm", "gate_w", "bias", "w13", "w13_s", "w2", "w2_s", "sgu", "sgu_s", "sw2", "sw2_s",
    )})  # fmt: skip


class MonoLayer:
    """A ratio-0 decoder layer under vLLM's mono decode (``MonoDecodeLayer.__call__``): its call asks ``_defers``
    whether it leaves partials, then runs the runner's forward; where that is not served, vLLM's runner's outputs."""

    def __init__(self, index, runner):
        self.index, self.runner, self.w, self.running = index, runner, weights(), False
        self.attn = SimpleNamespace(indexer=None, compressor=None, compress_ratio=0, **linears(()))
        self.engram = None
        self.mono = SimpleNamespace(
            ffn_only=False, next_layer=None, _whole_step=lambda layer, rows: (None, None, None)
        )

    def __call__(self, x, positions, input_ids, pre, post, comb, residual, hashes, mask):
        rows, t = x.shape[0], torch.zeros
        self.running = True
        assert DEFERS(self.mono, self, self.runner, rows) is FallbackReason.OUT_OF_CONTRACT
        out = FORWARD(
            self.runner, self.w, x, residual, post, comb, pre, positions, t(rows, dtype=torch.long),
            t(4, 64, 584, dtype=torch.uint8), t(rows, 1, 128, dtype=torch.int32), t(rows, dtype=torch.int32),
            t(rows, dtype=torch.int32),
        )  # fmt: skip
        self.running = False
        if isinstance(out, FallbackReason):
            return x + 1, residual + 1, post, comb, pre
        return out


def linked(captures):
    """CHAIN_LAYERS layers each linked to the next as vLLM's ``link_layers`` links them: none to a captured one."""
    runner = SimpleNamespace(
        pending=False, timeline=False, generic=False, experts=384, topk=6, tp=TP, swa_width=128,
        device=torch.device("cpu"), merges=lambda rows: False,
    )  # fmt: skip
    layers = [MonoLayer(i, runner) for i in range(CHAIN_LAYERS)]
    for layer, nxt in zip(layers, layers[1:]):
        layer.mono.next_layer = None if nxt.index in captures else nxt
    return Model(layers, captures)


@pytest.fixture
def served(monkeypatch, tp_group):
    """The op serving every call but the captured ones where ``declined["capture"]``: each served call's arguments by
    name, in order."""
    calls, declined = [], {"capture": False}

    class Op:
        @staticmethod
        def serving(*args, **kwargs):
            call = API.bind_partial(*args, **kwargs).arguments
            return FallbackReason.NOT_QUALIFIED if call["capture"] and declined["capture"] else object()

        def __call__(self, *args, **kwargs):
            call = API.bind_partial(*args, **kwargs).arguments
            calls.append(call)
            return call["x"] + 1, call["residual"] + 1, call["post"], call["comb"], call["pre"]

    monkeypatch.setattr(api, "deepseek_v41_mono_layer", Op())
    return calls, declined


def chained(m, rows=CHAIN_ROWS):
    """Two steps of ``rows`` rows through ``_run_layers`` (the first agrees each layer kind's verdict, kept by rows);
    the second's outputs."""
    torch.manual_seed(0)
    x, residual = torch.randn(rows, HIDDEN), torch.randn(rows, HC, HIDDEN)
    pre, post, comb = torch.rand(rows, HC), torch.rand(rows, HC, 1), torch.rand(rows, HC, HC)
    for _ in range(2):
        out = RUN_LAYERS(
            m, range(CHAIN_LAYERS), x, torch.arange(rows), None, pre, post, comb, residual, None, None, rows
        )
    return out


def flags(call):
    return {n: bool(call[n]) for n in ("x_partial", "shard_in", "out_partial", "shard_out", "capture")}


def test_the_call_before_a_capture_leaves_its_partials_whole(served):
    calls, _ = served
    chained(linked(captures=(2,)))
    assert [flags(c) for c in calls[CHAIN_LAYERS:]] == [
        {"x_partial": False, "shard_in": False, "out_partial": True, "shard_out": True, "capture": False},
        {"x_partial": True, "shard_in": True, "out_partial": True, "shard_out": False, "capture": False},
        {"x_partial": True, "shard_in": False, "out_partial": True, "shard_out": True, "capture": True},
        {"x_partial": True, "shard_in": True, "out_partial": False, "shard_out": False, "capture": False},
    ]


def test_captured_calls_in_a_row_hand_their_partials_on_whole(served):
    calls, _ = served
    chained(linked(captures=(1, 2, 3)))
    assert [flags(c) for c in calls[CHAIN_LAYERS:]] == [
        {"x_partial": False, "shard_in": False, "out_partial": True, "shard_out": False, "capture": False},
        {"x_partial": True, "shard_in": False, "out_partial": True, "shard_out": False, "capture": True},
        {"x_partial": True, "shard_in": False, "out_partial": True, "shard_out": False, "capture": True},
        {"x_partial": True, "shard_in": False, "out_partial": False, "shard_out": False, "capture": True},
    ]


def test_the_call_before_a_capture_the_op_declines_leaves_nothing(served):
    calls, declined = served
    declined["capture"] = True
    m = linked(captures=(2,))
    chained(m, rows=CHAIN_ROWS - 1)  # rows of its own: the ranks' verdicts are kept by rows
    assert [flags(c) for c in calls[CHAIN_LAYERS - 1 :]] == [
        {"x_partial": False, "shard_in": False, "out_partial": True, "shard_out": True, "capture": False},
        {"x_partial": True, "shard_in": True, "out_partial": False, "shard_out": False, "capture": False},
        {"x_partial": False, "shard_in": False, "out_partial": False, "shard_out": False, "capture": False},
    ]
    assert m.posts[-1] == 2  # vLLM's capture, made in the declined call's fallback


def test_an_index_layers_hand_offs_into_a_capture_leave_the_seam_whole():
    from aklr.plugins.vllm.models.deepseek_v41.index_layer.api import handoffs

    left = (0, MONO_ROWS, True)
    assert handoffs(left, True, MONO_ROWS) == {
        "x_partial": True, "shard_in": True, "out_partial": True, "shard_out": True,
    }  # fmt: skip
    assert handoffs(left, True, MONO_ROWS, whole=True) == {
        "x_partial": True, "shard_in": True, "out_partial": True, "shard_out": False,
    }  # fmt: skip
