# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Literal

import pytest
import torch
from pydantic import ValidationError

from aklr.core.contract.semantics import (
    Distribution,
    DType,
    FiniteDistribution,
    contains,
    register_distribution,
)
from aklr.core.contract.spec import DTypeSpec, TensorSpec


@register_distribution
class FilledDistribution(Distribution):
    """A plugin's kind as a test defines it: every value ``value``."""

    kind: Literal["test_filled"] = "test_filled"
    value: int

    def accepts_dtype(self, dtype):
        return dtype == DType.INT32

    def sample(self, shape, dtype, generator):
        return torch.full(tuple(shape), self.value, dtype=torch.int32)

    def contains(self, tensor, dtype):
        return bool((tensor == self.value).all())


def tensor(distribution):
    return TensorSpec(
        description="ids", shape=(4,), dtype=DTypeSpec(any_of=(DType.INT32,)), distribution=distribution
    )


def test_a_registered_kind_is_read_from_a_schema_like_a_core_one():
    spec = TensorSpec.model_validate(tensor(FilledDistribution(value=3)).model_dump(mode="json"))
    assert spec.distribution_for({}) == FilledDistribution(value=3)
    assert spec.model_dump(mode="json")["distribution"] == [[None, {"kind": "test_filled", "value": 3}]]


def test_a_registered_kind_draws_and_checks_by_its_own_class():
    item = tensor([[None, {"kind": "test_filled", "value": 5}]]).distribution_for({})
    assert item.sample((4,), DType.INT32, None).tolist() == [5, 5, 5, 5]
    assert contains({"kind": "test_filled", "value": 5}, torch.full((4,), 5, dtype=torch.int32), DType.INT32)
    assert not contains({"kind": "test_filled", "value": 5}, torch.zeros(4, dtype=torch.int32), DType.INT32)


def test_core_kinds_dump_as_before():
    spec = tensor(FiniteDistribution())
    assert spec.model_dump(mode="json")["distribution"] == [[None, {"kind": "finite"}]]
    assert TensorSpec.model_validate(spec.model_dump(mode="json")) == spec


def test_a_kind_core_has_or_another_class_holds_is_refused():
    class Finite(FilledDistribution):
        kind: Literal["finite"] = "finite"

    class Other(FilledDistribution):
        pass

    with pytest.raises(ValueError, match="taken"):
        register_distribution(Finite)
    with pytest.raises(ValueError, match="taken"):
        register_distribution(Other)
    assert register_distribution(FilledDistribution) is FilledDistribution


def test_an_unregistered_kind_is_refused():
    class Unregistered(FilledDistribution):
        kind: Literal["test_unregistered"] = "test_unregistered"

    with pytest.raises(ValidationError, match="not registered"):
        tensor([[None, {"kind": "test_unregistered", "value": 1}]])
    with pytest.raises(ValidationError):
        tensor(Unregistered(value=1))


def test_a_kind_not_a_string_is_refused_as_core_refuses_it():
    for kind in (["x"], {"x": 1}, 5):
        with pytest.raises(ValidationError):
            tensor([[None, {"kind": kind}]])
