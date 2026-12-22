# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The weight epoch on stand-ins of sglang's ModelRunner weight updater: when it moves, what its callbacks get and
may not do to the parameters, and which routes sglang-miles's development builds hook."""

import functools
import importlib
import re
from types import SimpleNamespace

import pytest
import torch

from aklr.core.contract.locate import op_packages
from aklr.plugins.sglang import hook, weight_epoch

# as the plugin does at start-up: importing an api module declares its routes
for package in op_packages():
    if package.startswith("aklr.plugins.sglang."):
        importlib.import_module(f"{package}.api")

UPDATER = "sglang.srt.model_executor.model_runner_components.weight_updater.WeightUpdater"
ROUTES = {declared.target: declared for declared in hook.routes()}
END, DISK, IPC = (
    ROUTES[f"{UPDATER}.{method}"].route
    for method in ("end_weight_update", "update_weights_from_disk", "update_weights_from_ipc")
)


@pytest.fixture
def on_change():
    """on_weight_epoch_change for the test alone: callbacks register for the process, so one registered here does
    nothing once its test is over."""
    live = [True]

    def register(callback):
        @functools.wraps(callback)
        def while_the_test_runs(model):
            if live:
                callback(model)

        weight_epoch.on_weight_epoch_change(while_the_test_runs)
        return callback

    yield register
    live.clear()


def loader(param, loaded):
    param.data.copy_(loaded)


def updater():
    """sglang's ModelRunner weight updater, as far as the routes read it, on a model of two parameters, one with
    the ``weight_loader`` sglang's linear layers set."""
    model = torch.nn.Linear(4, 2)
    model.weight.weight_loader = loader
    return SimpleNamespace(get_model=lambda: model)


def sglangs(log, result=None):
    """sglang's own update: writes the weights in place, as its loaders do."""

    def update(self, *args, **kwargs):
        self.get_model().weight.data.fill_(2.0)
        log.append(("sglang", args, kwargs))
        return result

    return update


@pytest.mark.parametrize(
    ("route", "args", "kwargs", "sglangs_kwargs"),
    [
        (END, (), {"run_post_load": True}, {"run_post_load": True}),
        (
            DISK,
            ("/weights", "auto"),
            {"recapture_cuda_graph": True},
            {"weight_name_filter": None, "recapture_cuda_graph": True},
        ),
        (IPC, ("request",), {}, {}),
    ],
    ids=["end_weight_update", "update_weights_from_disk", "update_weights_from_ipc"],
)
def test_an_update_moves_the_epoch_once_its_weights_are_final(on_change, route, args, kwargs, sglangs_kwargs):
    """sglang's call runs with its arguments and returns its result; the callbacks then get the model, its new
    weights in place."""
    log, self, start = [], updater(), weight_epoch.weight_epoch()
    on_change(
        lambda model: log.append(("callback", weight_epoch.weight_epoch(), model.weight.unique().tolist()))
    )
    assert route(sglangs(log, result=(True, "ok")), self, *args, **kwargs) == (True, "ok")
    assert [entry[0] for entry in log] == ["sglang", "callback"]
    assert log[0][1:] == (args, sglangs_kwargs) and log[1][1:] == (start + 1, [2.0])
    route(sglangs(log), self, *args, **kwargs)
    assert weight_epoch.weight_epoch() == start + 2


def test_an_update_that_raised_moves_the_epoch_too(on_change):
    """sglang may have written part of the weights before it raised."""
    called, start = [], weight_epoch.weight_epoch()
    on_change(called.append)

    def raises(self, *, run_post_load):
        raise ValueError("a bucket did not load")

    with pytest.raises(ValueError, match="a bucket did not load"):
        END(raises, updater(), run_post_load=False)
    assert weight_epoch.weight_epoch() == start + 1 and len(called) == 1


def test_on_weight_epoch_change_returns_its_callback():
    def refresh(model):
        pass

    assert weight_epoch.on_weight_epoch_change(refresh) is refresh


def replace(model):
    model.weight = torch.nn.Parameter(model.weight.detach().clone())


def move(model):
    model.bias.data = model.bias.data.clone()


def strip(model):
    del model.weight.weight_loader


def rebind(model):
    model.weight.weight_loader = lambda param, loaded: None


def transpose(model):
    model.weight.data = model.weight.data.t()


def retype(model):
    model.bias.requires_grad_(False)
    model.bias.data = model.bias.data.view(torch.int32)


def unload(model):
    model.bias.weight_loader = None


@pytest.mark.parametrize(
    ("callback", "named"),
    [
        (replace, "weight"),
        (move, "bias"),
        (strip, "weight"),
        (rebind, "weight"),
        (transpose, "weight"),
        (retype, "bias"),
        (unload, "bias"),
    ],
)
def test_a_callback_that_changes_a_parameter_ends_the_update(on_change, callback, named):
    """sglang loads the next update through each parameter's weight_loader, into the memory its captured graphs
    and its peers hold: a callback leaves the parameter, its memory and its weight_loader as they were."""
    on_change(callback)
    with pytest.raises(RuntimeError, match=rf"{callback.__name__}.*\b{named}\b"):
        END(sglangs([]), updater(), run_post_load=False)


def test_a_callback_that_unties_a_parameter_ends_the_update(on_change):
    """A weight two modules share (an lm_head on the embedding) is checked at each name it is bound to."""
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    model[1].weight = model[0].weight

    def untie(model):
        del model[1].weight

    on_change(untie)
    with pytest.raises(RuntimeError, match=r"untie.*\b1\.weight\b"):
        END(
            lambda self, *, run_post_load: None, SimpleNamespace(get_model=lambda: model), run_post_load=False
        )


def test_a_callback_refreshes_its_copy_in_place(on_change):
    """What a callback is for: a copy derived from the weights, refreshed where a captured graph holds it."""
    self = updater()
    copy = self.get_model().weight.detach().clone()
    address = copy.data_ptr()
    on_change(lambda model: copy.copy_(model.weight))
    END(sglangs([]), self, run_post_load=False)
    assert copy.data_ptr() == address and copy.unique().tolist() == [2.0]


def test_an_update_logs_the_epoch_and_the_weight_loaders_it_left(caplog):
    caplog.set_level("INFO", logger=weight_epoch.__name__)
    END(sglangs([]), updater(), run_post_load=False)
    assert re.search(
        rf"aklr weight epoch {weight_epoch.weight_epoch()} \(end_weight_update\): \d+ callbacks, "
        "weight_loader on 1 of 2 parameters",
        caplog.text,
    )


@pytest.mark.parametrize(
    ("installed", "admitted"),
    [
        ("1.0.1.dev99", True),
        ("1.0.1.dev150", True),
        ("1.0.1.dev98", False),
        ("1.0.0", False),
        ("1.0.1", False),
        ("1.0.2.dev1", False),
    ],
)
def test_1_0_0s_miles_builds_are_the_1_0_1_development_builds_from_dev99(installed, admitted):
    """The Miles RL image's sglang (1.0.1.dev99+gafce681fd), and the builds after it up to the release."""
    assert hook.sglang_version_matches(installed, (hook.MILES_BY_RELEASE["1.0.0"],)) is admitted


@pytest.mark.parametrize(
    "target",
    [
        f"{UPDATER}.end_weight_update",
        f"{UPDATER}.update_weights_from_disk",
        f"{UPDATER}.update_weights_from_ipc",
        "sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward",
        "sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet._forward_input_proj",
        "sglang.srt.models.qwen3_5.Qwen3_5AttentionDecoderLayer.self_attention",
        "sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock.forward",
        "sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock._forward_router_experts",
    ],
)
def test_qwen3_5s_routes_and_the_epoch_hook_sglang_miles_and_the_release(target):
    """Without them AKLR hooks nothing of Qwen3.5 on the Miles image and logs one line."""
    versions = ROUTES[target].versions
    assert hook.sglang_version_matches("1.0.1.dev99", versions)
    assert hook.sglang_version_matches("1.0.0", versions)


def test_select_experts_stays_sglangs_on_sglang_miles():
    """sglang-miles forces the routed experts (--enable-routed-experts-forcing) inside select_experts, before it
    captures them for the rollout routing replay; the route, written on 1.0.0, does not."""
    versions = ROUTES["sglang.srt.layers.moe.topk.select_experts"].versions
    assert not hook.sglang_version_matches("1.0.1.dev99", versions)
