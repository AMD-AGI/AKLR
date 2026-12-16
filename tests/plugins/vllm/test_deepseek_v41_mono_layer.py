# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSpark captures of DeepSeek-V4.1's target layers on vLLM (CPU): vLLM's ``DeepseekV4Model._run_layers`` takes
the hidden state the draft reads of a layer's input as the mean over the streams of the post owed to it, between two
layers' calls. The route hands a capture to the next layer's call where that call reaches the mono layer's route (its
launch writes it, or its fallback makes vLLM's), and makes vLLM's capture where the call does not reach that route,
or where the call does not take it."""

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
    """vLLM's mono decode module: its flush of a merged launch, none pending here."""
    module = types.ModuleType("vllm.models.deepseek_v41.amd.mono_decode")
    module.flush = lambda: None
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
