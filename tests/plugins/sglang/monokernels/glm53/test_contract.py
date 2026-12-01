# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""GLM-5.3 monokernel contracts: page-table domain and draws."""

import pytest

from tests.op_case import OpCase


@pytest.mark.parametrize("contract_id", ["glm53_moe_index_layer@1.0", "glm53_dense_index_layer@1.0"])
def test_glm53_a_kv_pool_smaller_than_the_page_table_is_outside_the_domain(contract_id: str) -> None:
    """A page table names pages of the KV pool: max_pages of them must fit in it."""
    point = OpCase.of(contract_id).point
    page_size = point.axes["n_slots"] // point.axes["max_pages"]
    with pytest.raises(ValueError, match="outside the domain"):
        OpCase(point.model_copy(update={"axes": {**point.axes, "n_slots": page_size}}))


def test_glm53_page_table_names_only_pages_of_the_kv_pool() -> None:
    """The index-K cache may hold a page more than the KV pool, as SGLang's does; the page table never names it."""
    point = OpCase.of("glm53_moe_index_layer@1.0").point
    page_size = point.axes["n_slots"] // point.axes["max_pages"]
    case = OpCase(point.model_copy(update={"axes": {**point.axes, "n_pages": point.axes["n_pages"] + 1}}))
    assert int(case.inputs()["page_table"].max()) < point.axes["n_slots"] // page_size
