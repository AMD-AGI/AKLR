# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""On a Miles RL image, without a GPU: what AKLR's routes take of sglang-miles is still what they were audited on.

sglang-miles is a development build that moves between images, and a rollout engine whose routes no longer fit
it serves sglang's own code, or fails at its first weight update, on a node that was allocated for it. These
tests run in the image itself (``python -m pytest tests/plugins/sglang/test_miles_compat.py``, a few seconds on a
CPU) and are skipped on any other sglang, all but the ones of the checks themselves."""

import ast
import dataclasses
import importlib
import importlib.metadata
import importlib.util
import inspect
import pkgutil
from pathlib import Path

import pytest

from aklr.core.contract.locate import op_packages
from aklr.core.runtime.dispatch import SGLANG_HOOKED_METHOD, register_sglang_plugin
from aklr.plugins.sglang import hook

# at collection, as the plugin does at start-up: importing these declares their routes
for package in op_packages():
    if package.startswith("aklr.plugins.sglang."):
        importlib.import_module(f"{package}.api")
for module in ("aiter_gemm", "weight_epoch", "speculative.dspark_verify_logits", "speculative.dsv41_glue"):
    importlib.import_module(f"aklr.plugins.sglang.{module}")
ROUTES = {declared.target: declared for declared in hook.routes()}

UPDATER = "sglang.srt.model_executor.model_runner_components.weight_updater.WeightUpdater"
# the routes audited on sglang-miles: the weight epoch's, and those a Qwen3.5 rollout engine serves through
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
SELECT_EXPERTS = "sglang.srt.layers.moe.topk.select_experts"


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


def fields(owner) -> set[str]:
    """The instance fields a dataclass declares, inherited ones included. ``hasattr`` on the class would miss a
    field without a default and take a method of the name for one."""
    assert dataclasses.is_dataclass(owner), f"{owner!r} is no dataclass any more"
    return {field.name for field in dataclasses.fields(owner)}


def test_a_field_is_one_the_dataclass_declares_not_a_method_of_its_name():
    @dataclasses.dataclass(kw_only=True)
    class Audited:
        query_start_loc: object
        mamba_cache_indices: object

    @dataclasses.dataclass(kw_only=True)
    class Drifted:
        query_start_loc: object
        mamba_slot_ids: object

        def mamba_cache_indices(self):
            return self.mamba_slot_ids

    assert not hasattr(Audited, "mamba_cache_indices") and hasattr(Drifted, "mamba_cache_indices")
    assert "mamba_cache_indices" in fields(Audited)
    assert "mamba_cache_indices" not in fields(Drifted)


def test_a_class_that_is_no_dataclass_any_more_has_no_fields():
    class Drifted:
        get_model = None

    with pytest.raises(AssertionError, match="no dataclass"):
        fields(Drifted)


@pytest.mark.parametrize("target", AUDITED)
def test_an_audited_route_is_hooked_on_this_build_and_takes_its_targets_parameters(miles, target):
    declared = ROUTES[target]
    assert hook.sglang_version_matches(miles, declared.versions)
    taken = parameters(declared.route)
    if declared.around:  # it takes sglang's own call first, then the target's parameters
        assert taken[0][0] == "orig", taken[0]
        taken = taken[1:]
    assert taken == parameters(pkgutil.resolve_name(target))


def test_select_experts_is_there_and_stays_sglangs(miles):
    """sglang-miles forces and captures the routed experts inside it for the rollout routing replay."""
    assert callable(pkgutil.resolve_name(SELECT_EXPERTS))
    assert not hook.sglang_version_matches(miles, ROUTES[SELECT_EXPERTS].versions)


def test_the_weight_updater_holds_get_model_as_a_field(miles):
    """The weight epoch's routes call it for the model whose weights an update just wrote."""
    assert "get_model" in fields(pkgutil.resolve_name(UPDATER))


def test_the_forward_metadata_holds_mamba_cache_indices_as_a_field(miles):
    """The GDN routes index the recurrent state pools by it."""
    metadata = pkgutil.resolve_name("sglang.srt.layers.attention.mamba.mamba2_metadata.ForwardMetadata")
    assert "mamba_cache_indices" in fields(metadata)


def test_the_gdn_backend_inherits_state_layer_cache(miles):
    """The GDN routes read a layer's conv and SSM state pools through it."""
    backend = pkgutil.resolve_name("sglang.srt.layers.attention.linear.gdn_backend.GDNAttnBackend")
    state_layer_cache = inspect.getattr_static(backend, "state_layer_cache")
    assert inspect.isfunction(state_layer_cache)
    assert [name for name, *_ in parameters(state_layer_cache)] == ["self", "layer_id"]


@pytest.mark.parametrize(
    ("module", "entry"),
    [
        ("sglang.srt.managers.scheduler", "run_scheduler_process"),
        ("sglang.srt.managers.detokenizer_manager", "run_detokenizer_process"),
    ],
)
def test_a_servers_processes_load_the_plugins_in_the_functions_their_role_is_read_from(miles, module, entry):
    """``hook.process_role`` names a process by the ``run_<role>_process`` its plugins load in."""
    source = Path(importlib.util.find_spec(module).origin).read_text(encoding="utf-8")
    (function,) = [
        node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == entry
    ]
    called = {ast.unparse(node.func) for node in ast.walk(function) if isinstance(node, ast.Call)}
    assert "load_plugins" in called


def test_sglang_applies_the_audited_hooks_and_no_other(miles, monkeypatch, caplog):
    """A start as a rollout engine's scheduler makes it, as far as its confirmation: sglang's own registry wraps
    each audited target and the hook AKLR starts its dispatch from, and nothing AKLR did not audit on this build,
    ``select_experts`` least of all."""
    from sglang.srt.plugins.hook_registry import HookRegistry

    # what sglang is about to wrap, put back as it is once the test ends
    monkeypatch.setattr(HookRegistry, "apply_hooks", inspect.getattr_static(HookRegistry, "apply_hooks"))
    hooked = (*AUDITED, SGLANG_HOOKED_METHOD)
    for target in hooked:
        owner, _, name = target.rpartition(".")
        owner = pkgutil.resolve_name(owner)
        monkeypatch.setattr(owner, name, inspect.getattr_static(owner, name))
    monkeypatch.setenv("AKLR_BOOT_ID", "l0")
    try:
        register_sglang_plugin()
        hook.install((SGLANG_HOOKED_METHOD,))
        HookRegistry.apply_hooks()
    finally:
        HookRegistry.reset()
    (line,) = [r.message for r in caplog.records if r.message.startswith("aklr applied ")]
    assert line.startswith(
        f"aklr applied {len(hooked)}/{len(hooked)} sglang hooks on sglang {miles}; boot_id=l0 "
    )
    assert sorted(line.rpartition(" targets=")[2].split(",")) == sorted(hooked)
