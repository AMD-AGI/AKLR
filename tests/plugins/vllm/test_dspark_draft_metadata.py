# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The route that leaves a DSpark drafter's layers without attention metadata in the target's step, with stand-ins for
vLLM's attention groups: which group it takes and which it leaves."""

import dataclasses
from types import SimpleNamespace

import pytest

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.layers import draft_metadata

CALLEE = "vllm.v1.worker.gpu.model_runner.init_attn_backend"
(INIT,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)
TARGET = [f"model.layers.{i}.self_attn" for i in range(3, 96, 4)]
DRAFT = [f"draft_model.layers.{i}.self_attn" for i in range(5)]


# slotted, and asking a builder about in-place updates, as vLLM's AttentionGroup is
@dataclasses.dataclass(eq=False, slots=True)
class Group:
    layer_names: list
    backend: object
    metadata_builders: list

    @property
    def supports_draft_decode_metadata_update(self):
        assert self.metadata_builders
        return self.metadata_builders[0].supports_draft_decode_metadata_update


def group_of(names, backend="ROCM_AITER_MLA", in_place=False, builders=1):
    named = SimpleNamespace(get_name=lambda: backend)
    builder = SimpleNamespace(supports_draft_decode_metadata_update=in_place)
    return Group(list(names), named, [builder] * builders)


def config(method="dspark"):
    return SimpleNamespace(speculative_config=SimpleNamespace(method=method))


def taken(method="dspark", names=DRAFT, **draft):
    target, drafter = group_of(TARGET), group_of(DRAFT, **draft)
    before = list(drafter.metadata_builders)
    out = draft_metadata.drop_draft_builders([[], [target, drafter]], config(method), set(names))
    return target, drafter, before, out


def test_only_the_drafters_group_loses_its_metadata_builders():
    target, drafter, _, out = taken()
    assert out == [drafter]
    assert drafter.metadata_builders == [] and len(target.metadata_builders) == 1


@pytest.mark.parametrize(
    "case",
    [
        dict(method="eagle"),
        dict(backend="ROCM_AITER_FA"),
        dict(in_place=True),
        dict(builders=0),
        dict(names=()),
        dict(names=DRAFT[:2]),
    ],
    ids=["not dspark", "another backend", "updated in place", "no builder", "no drafter", "a mixed group"],
)
def test_anything_else_is_left_as_vllm_made_it(case):
    target, drafter, before, out = taken(**case)
    assert out == [] and drafter.metadata_builders == before and len(target.metadata_builders) == 1


def test_of_two_drafters_groups_only_the_one_whose_metadata_nothing_reads_is_taken():
    target, mla, other = group_of(TARGET), group_of(DRAFT[:3]), group_of(DRAFT[3:], backend="ROCM_AITER_FA")
    assert draft_metadata.drop_draft_builders([[target, mla, other]], config(), set(DRAFT)) == [mla]
    assert mla.metadata_builders == [] and len(other.metadata_builders) == 1


def test_one_mixed_group_leaves_a_pure_drafters_group_too():
    target, drafter, mixed = group_of(TARGET), group_of(DRAFT), group_of([TARGET[0], DRAFT[0]])
    assert draft_metadata.drop_draft_builders([[target, drafter, mixed]], config(), set(DRAFT)) == []
    assert len(drafter.metadata_builders) == 1 and len(mixed.metadata_builders) == 1


def test_a_drafter_with_no_target_group_beside_it_is_left():
    drafter = group_of(DRAFT)
    assert draft_metadata.drop_draft_builders([[drafter]], config(), set(DRAFT)) == []
    assert len(drafter.metadata_builders) == 1


def test_the_route_wraps_what_vllm_initializes(monkeypatch):
    target, drafter, calls = group_of(TARGET), group_of(DRAFT), []

    def init_attn_backend(*args):
        calls.append(args)
        return [[target, drafter]], "support", [12288]

    monkeypatch.setattr(draft_metadata, "original", lambda route: init_attn_backend)
    made = INIT("cache", config(), "device", draft_layer_names=set(DRAFT))
    assert made == ([[target, drafter]], "support", [12288]) and len(calls) == 1
    assert drafter.metadata_builders == [] and len(target.metadata_builders) == 1


def test_aklr_disable_turns_the_route_off(monkeypatch):
    monkeypatch.setattr(env, "disabled_contracts", lambda: frozenset({draft_metadata.ROUTE_ID}))
    out = INIT("cache", config(), "device", draft_layer_names=set(DRAFT))
    assert out is FallbackReason.DISABLED
