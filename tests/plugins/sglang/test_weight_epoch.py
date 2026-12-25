# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The weight epoch on a stand-in of sglang's weight updater: when it moves, what its callbacks get, and what they
may not do to the parameters."""

import contextlib
import functools
import re
from types import SimpleNamespace

import pytest
import torch

from aklr.plugins.sglang import hook, weight_epoch

UPDATER = "sglang.srt.model_executor.model_runner_components.weight_updater.WeightUpdater."
ROUTES = {r.target.removeprefix(UPDATER): r.route for r in hook.routes() if r.target.startswith(UPDATER)}


@pytest.fixture
def on_change():
    """Registers a callback for the test alone: one registers for the process, so it does nothing afterwards."""
    live = [True]

    def register(callback):
        weight_epoch.on_weight_epoch_change(functools.wraps(callback)(lambda model: live and callback(model)))

    yield register
    live.clear()


def updater():
    """sglang's updater, as far as the routes read it, on a model whose second layer is tied to the first."""
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4, bias=False))
    model[0].weight.weight_loader = torch.Tensor.copy_
    model[1].weight = model[0].weight
    return SimpleNamespace(get_model=lambda: model)


@pytest.mark.parametrize("raises", [False, True])
@pytest.mark.parametrize(
    ("method", "args", "kwargs"),
    [
        ("end_weight_update", (), {"run_post_load": True}),
        ("update_weights_from_disk", ("/weights", "auto", None, True), {}),
        ("update_weights_from_ipc", ("request",), {}),
    ],
)
def test_an_update_moves_the_epoch_once_its_weights_are_written(
    on_change, caplog, method, args, kwargs, raises
):
    """Also where sglang's call raised: part of the weights may be written."""
    seen = []
    on_change(lambda model: seen.append(model[0].weight.unique().tolist()))

    def sglangs(self, *given, **named):
        assert (given, named) == (args, kwargs)
        self.get_model()[0].weight.data.fill_(2.0)
        if raises:
            raise ValueError("a bucket did not load")
        return True, "ok"

    caplog.set_level("INFO", logger=weight_epoch.__name__)
    for _ in range(2):
        with pytest.raises(ValueError, match="a bucket") if raises else contextlib.nullcontext():
            assert ROUTES[method](sglangs, updater(), *args, **kwargs) == (True, "ok")
    assert seen == [[2.0], [2.0]]
    line = rf"aklr weight epoch (\d+) \({method}\): \d+ callbacks, weight_loader on 2 of 3 parameters"
    first, second = map(int, re.findall(line, caplog.text))
    assert second == first + 1


def replace(model):
    model[1].weight = torch.nn.Parameter(model[1].weight.detach().clone())


def move(model):
    model[0].bias.data = model[0].bias.data.clone()


def transpose(model):
    model[0].weight.data = model[0].weight.data.t()


def strip(model):
    del model[0].weight.weight_loader


@pytest.mark.parametrize(
    ("callback", "changed"),
    [
        (replace, "1.weight"),
        (move, "0.bias"),
        (transpose, "0.weight, 1.weight"),
        (strip, "0.weight, 1.weight"),
    ],
)
def test_a_callback_that_changes_a_parameter_ends_the_update(on_change, callback, changed):
    on_change(callback)
    with pytest.raises(RuntimeError, match=rf"{callback.__name__} .*\({changed}\)"):
        ROUTES["end_weight_update"](lambda self, run_post_load: None, updater(), run_post_load=False)
