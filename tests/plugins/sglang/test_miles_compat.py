# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The routes a rollout engine on sglang-miles serves through, and what they read of it.

sglang-miles is a development build that moves between images: a route that no longer fits it fails on a node that
was allocated for it. All tests but the first need a Miles image and no GPU, and are skipped on any other sglang."""

import dataclasses
import importlib
import importlib.metadata
import inspect
import pkgutil

import pytest

from aklr.core.contract.locate import op_packages
from aklr.plugins.sglang import hook

# at collection, as the plugin does at start-up: importing these declares their routes
for package in op_packages():
    if package.startswith("aklr.plugins.sglang."):
        importlib.import_module(f"{package}.api")
for module in (
    "aiter_capture",
    "aiter_gemm",
    "weight_epoch",
    "speculative.dspark_verify_logits",
    "speculative.dsv41_glue",
):
    importlib.import_module(f"aklr.plugins.sglang.{module}")
ROUTES = {declared.target: declared for declared in hook.routes()}

UPDATER = "sglang.srt.model_executor.model_runner_components.weight_updater.WeightUpdater"
# the routes checked against sglang-miles: the weight epoch's, and those of a Qwen3.5 rollout engine
AUDITED = (
    f"{UPDATER}.end_weight_update",
    f"{UPDATER}.update_weights_from_disk",
    f"{UPDATER}.update_weights_from_ipc",
    "sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward",
    "sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet._forward_input_proj",
    "sglang.srt.models.qwen3_5.Qwen3_5AttentionDecoderLayer.self_attention",
    "sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock.forward",
    "sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock._forward_router_experts",
)


@pytest.mark.parametrize(
    ("version", "hooked"),
    [("1.0.1.dev98", ()), ("1.0.1.dev99", AUDITED), ("1.0.1.dev150", AUDITED), ("1.0.1", ())],
)
def test_the_miles_builds_after_1_0_0_hook_the_audited_routes_and_no_other(version, hooked):
    """Not ``select_experts``: sglang-miles forces and records the routed experts inside it."""
    matching = {target for target, r in ROUTES.items() if hook.sglang_version_matches(version, r.versions)}
    assert matching == set(hooked)


@pytest.fixture
def miles() -> str:
    """The installed sglang, a build one of ``MILES_BY_RELEASE``'s ranges admits."""
    try:
        installed = hook.sglang_version()
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("sglang is not installed")
    if not hook.sglang_version_matches(installed, tuple(hook.MILES_BY_RELEASE.values())):
        pytest.skip(f"sglang {installed} is not a Miles build")
    return installed


def parameters(fn):
    return [(p.name, p.kind, p.default) for p in inspect.signature(fn).parameters.values()]


@pytest.mark.usefixtures("miles")
@pytest.mark.parametrize("target", AUDITED)
def test_an_audited_route_takes_its_targets_parameters(target):
    taken = parameters(ROUTES[target].route)
    if ROUTES[target].around:  # sglang's own call comes first
        taken = taken[1:]
    assert taken == parameters(pkgutil.resolve_name(target))


@pytest.mark.usefixtures("miles")
@pytest.mark.parametrize(
    ("owner", "field"),
    [
        (UPDATER, "get_model"),
        ("sglang.srt.layers.attention.mamba.mamba2_metadata.ForwardMetadata", "mamba_cache_indices"),
        ("sglang.srt.layers.attention.aiter_backend.ForwardMetadata", "decode_num_partitions"),
    ],
)
def test_what_a_route_reads_is_still_a_field(owner, field):
    """Asked of the dataclass: ``hasattr`` misses a field without a default and takes a method of its name for one."""
    assert field in {f.name for f in dataclasses.fields(pkgutil.resolve_name(owner))}


@pytest.mark.usefixtures("miles")
def test_the_gdn_backend_hands_a_layers_state_pools_by_layer_id():
    backend = pkgutil.resolve_name("sglang.srt.layers.attention.linear.gdn_backend.GDNAttnBackend")
    assert list(inspect.signature(backend.state_layer_cache).parameters) == ["self", "layer_id"]


def test_sglangs_registry_applies_the_audited_hooks(miles, monkeypatch, caplog):
    """The start of a rollout engine's scheduler on a CPU, as far as the line that names the hooks it serves through."""
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.plugins.hook_registry import HookRegistry

    # what sglang is about to wrap, put back as it is once the test ends
    for target in AUDITED:
        owner, _, name = target.rpartition(".")
        owner = pkgutil.resolve_name(owner)
        monkeypatch.setattr(owner, name, inspect.getattr_static(owner, name))
    monkeypatch.setattr(ModelRunner, "init_torch_distributed", lambda self: None)
    try:
        hook.install()
        HookRegistry.apply_hooks()
        ModelRunner.init_torch_distributed(None)
    finally:
        HookRegistry.reset()
    line = caplog.messages[-1]
    assert line.startswith(f"aklr applied {len(AUDITED)} sglang hooks on sglang {miles}; ")
    assert line.rpartition(" targets=")[2].split(",") == sorted(AUDITED)
