# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""PagedBlocksDistribution and PagedSlotsDistribution: a paged cache's block table, and the slots a step's new
tokens are written to, drawn against that table."""

import pytest
import torch

from aklr.core.contract.semantics import PagedBlocksDistribution, PagedSlotsDistribution, row_major_inputs

BLOCK = 16


def step(batch, new, max_blocks, n_blocks, seed):
    """(block table, context lengths, row offsets, slots) of ``batch`` requests of ``new`` new tokens."""
    generator = torch.Generator().manual_seed(seed)
    table = PagedBlocksDistribution(hi=n_blocks - 1).sample((batch, max_blocks), "int32", generator)
    seqused = torch.randint(new, max_blocks * BLOCK + 1, (batch,), generator=generator).int()
    offsets = (torch.arange(batch + 1) * new).int()
    slots = PagedSlotsDistribution(
        block_table="block_table",
        seqused="seqused_k",
        cu_seqlens="cu_seqlens_q",
        block_size=BLOCK,
        hi=n_blocks * BLOCK - 1,
    )
    drawn = slots.sample(
        (batch * new,), "int64", generator, block_table=table, seqused=seqused, cu_seqlens=offsets
    )
    return table, seqused, offsets, drawn, slots


def homes(table, seqused, offsets):
    """The slot each row's request names at the row's position."""
    lengths = offsets.long().diff()
    request = torch.arange(lengths.numel()).repeat_interleave(lengths)
    position = (seqused.long() - lengths - offsets.long()[:-1])[request] + torch.arange(request.numel())
    return table.long()[request, position // BLOCK] * BLOCK + position % BLOCK


def test_a_table_names_no_block_twice():
    distribution = PagedBlocksDistribution(hi=499)
    table = distribution.sample((12, 40), "int32", torch.Generator().manual_seed(0))
    assert table.dtype == torch.int32 and distribution.contains(table, "int32")
    assert table.unique().numel() == table.numel() and int(table.max()) > 400


def test_a_table_larger_than_the_cache_repeats_its_blocks():
    distribution = PagedBlocksDistribution(hi=7)
    table = distribution.sample((3, 4), "int32", torch.Generator().manual_seed(0))
    assert distribution.contains(table, "int32") and table.unique().numel() == 8
    assert table.flatten()[8:].equal(table.flatten()[:4])


@pytest.mark.parametrize(
    ("values", "inside"),
    [([0, 3, 3, 9], True), ([10], False), ([-1], False)],
    ids=["within", "past", "negative"],
)
def test_a_table_contains_every_block_of_the_cache(values, inside):
    distribution = PagedBlocksDistribution(hi=9)
    assert distribution.contains(torch.tensor(values, dtype=torch.int32), "int32") is inside


@pytest.mark.parametrize("seed", range(4))
def test_slots_are_the_tables_at_the_new_tokens_positions_but_the_padded_and_the_displaced(seed):
    table, seqused, offsets, drawn, distribution = step(
        batch=24, new=8, max_blocks=12, n_blocks=512, seed=seed
    )
    assert drawn.dtype == torch.int64 and distribution.contains(drawn, "int64")
    home = homes(table, seqused, offsets)
    tied, padded = drawn == home, drawn < 0
    displaced = ~tied & ~padded
    # most rows as an engine writes them, some of each other kind
    assert int(tied.sum()) > 120 and int(padded.sum()) > 5 and int(displaced.sum()) > 5
    assert drawn[padded].eq(-1).all()
    # a displaced row keeps its offset in a block no table names
    assert (drawn[displaced] % BLOCK).equal(home[displaced] % BLOCK)
    assert not torch.isin(drawn[displaced] // BLOCK, table.long()).any()
    # no table names a written slot at another position: every block is named once, a written slot once
    written = drawn[~padded]
    assert written.unique().numel() == written.numel()


def test_a_row_whose_block_is_named_twice_is_padded():
    """A table larger than the cache: a slot there would be named at two positions."""
    table, seqused, offsets, drawn, distribution = step(batch=3, new=2, max_blocks=4, n_blocks=8, seed=1)
    named = torch.bincount(table.flatten().long(), minlength=8)
    home = homes(table, seqused, offsets)
    assert int((named > 1).sum()) == 4
    assert drawn[named[home // BLOCK] > 1].eq(-1).all() and distribution.contains(drawn, "int64")


def test_displaced_rows_past_the_free_blocks_are_padded():
    """Every block named: no row has anywhere else to go."""
    table, seqused, offsets, drawn, _ = step(batch=4, new=8, max_blocks=2, n_blocks=8, seed=3)
    home = homes(table, seqused, offsets)
    assert ((drawn == home) | (drawn == -1)).all()


def test_a_seed_draws_the_same_slots():
    first, second = (step(batch=8, new=8, max_blocks=6, n_blocks=128, seed=5)[3] for _ in range(2))
    assert first.equal(second)


def test_metadata_of_other_rows_is_refused():
    distribution = PagedSlotsDistribution(
        block_table="block_table", seqused="seqused_k", cu_seqlens="cu_seqlens_q", block_size=BLOCK, hi=127
    )
    with pytest.raises(ValueError):
        distribution.sample(
            (5,),
            "int64",
            torch.Generator(),
            block_table=torch.zeros(2, 2, dtype=torch.int32),
            seqused=torch.tensor([8, 8], dtype=torch.int32),
            cu_seqlens=torch.tensor([0, 2, 4], dtype=torch.int32),
        )


@pytest.mark.parametrize(
    ("values", "inside"),
    [([5, -1, -1, 9], True), ([5, -7, 9], True), ([5, 5], False), ([128], False)],
    ids=["padded_rows", "any_negative", "a_slot_twice", "past_the_cache"],
)
def test_slots_contain_distinct_written_slots_and_padding(values, inside):
    distribution = PagedSlotsDistribution(
        block_table="block_table", seqused="seqused_k", cu_seqlens="cu_seqlens_q", block_size=BLOCK, hi=127
    )
    assert distribution.contains(torch.tensor(values, dtype=torch.int64), "int64") is inside


def test_a_workloads_draw_hands_the_named_inputs_to_the_slots():
    """row_major_inputs draws an input that names others against their drawn values."""
    slots = PagedSlotsDistribution(
        block_table="block_table", seqused="seqused_k", cu_seqlens="cu_seqlens_q", block_size=BLOCK, hi=511
    )
    distributions = {
        "cu_seqlens_q": {"kind": "bounded_cu_seqlens", "total": 8, "max_seqlen": 2},
        "seqused_k": {"kind": "int_range", "lo": 2, "hi": 64},
        "block_table": PagedBlocksDistribution(hi=31).model_dump(mode="json"),
        "slot_mapping": slots.model_dump(mode="json"),
    }
    shapes = {"cu_seqlens_q": [5], "seqused_k": [4], "block_table": [4, 4], "slot_mapping": [8]}
    dtypes = {"cu_seqlens_q": "int32", "seqused_k": "int32", "block_table": "int32", "slot_mapping": "int64"}
    schema = {
        "name": "paged",
        "axes": {},
        "inputs": {
            name: {"shape": shapes[name], "dtype": {"any_of": [dtypes[name]]}} for name in distributions
        },
    }
    drawn = row_major_inputs(schema, {"axes": {}}, distributions, input_set="trial 0", device="cpu")
    home = homes(drawn["block_table"], drawn["seqused_k"], drawn["cu_seqlens_q"])
    slot = drawn["slot_mapping"]
    assert (
        int((slot == home).sum()) >= 4
        and ((slot == home) | (slot < 0) | (slot % BLOCK == home % BLOCK)).all()
    )


def test_a_contract_declares_the_inputs_a_draw_reads_before_it():
    """The inputs are drawn in declaration order: one drawn against another comes after it."""
    from aklr.core.contract.op import OpContract
    from aklr.core.contract.registry import ContractRegistry

    contract = ContractRegistry.default().get("muse_spark_attn_core@1.0")
    fields = {name: getattr(contract, name) for name in OpContract.model_fields}
    inputs = dict(contract.inputs)
    reordered = {"slot_mapping": inputs.pop("slot_mapping"), **inputs}
    with pytest.raises(ValueError, match="not a required tensor input declared before it"):
        OpContract(**{**fields, "contract_id": "paged_order@1.0", "inputs": reordered})
